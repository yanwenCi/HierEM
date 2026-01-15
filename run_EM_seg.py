import os
import argparse
from re import T
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from dataloaders import MultiReaderDataset
import cv2
import numpy as np
from utils import get_unet, sigmoid_ramp, SoftDiceBCELoss
from multiset_dataloader import HierEMDataset, make_train_transform_3d, make_val_transform_3d

# ===========================
# Deep-EM core
# ===========================
def init_reader_params(num_readers, device):
    """
    Initialise sensitivities and specificities for each reader.
    """
    # reasonable starting guess
    sens = torch.full((num_readers,), 0.9, dtype=torch.float32).to(device)  
    spec = torch.full((num_readers,), 0.9, dtype=torch.float32).to(device)
    return sens, spec

def compute_q_from_readers_only(masks, sens, spec, pi=0.5, eps=1e-6):
    """
    Compute q_i = P(Z=1 | Y) per voxel for a batch, Dawid–Skene style.

    masks: (B, R, *spatial)  reader labels Y_{ir} in {0,1}
    sens:  (R,)              sensitivities α_r
    spec:  (R,)              specificities β_r
    pi:    float             prevalence P(Z=1)  (can be learned separately)

    returns:
      q: (B, 1, *spatial)
    """
    device = masks.device
    sens = sens.to(device)
    spec = spec.to(device)

    Y = (masks > 0.5).float()           # (B,R,...)
    spatial_dims = masks.shape[2:]
    R = Y.shape[1]

    sens_r = sens.view(1, R, *([1] * len(spatial_dims)))  # (1,R,1,1,...)
    spec_r = spec.view(1, R, *([1] * len(spatial_dims)))

    # P(Y_r | Z=1) and P(Y_r | Z=0)
    p_y_given_z1 = Y * sens_r + (1.0 - Y) * (1.0 - sens_r)
    p_y_given_z0 = Y * (1.0 - spec_r) + (1.0 - Y) * spec_r

    p_y_given_z1 = torch.clamp(p_y_given_z1, eps, 1.0 - eps)
    p_y_given_z0 = torch.clamp(p_y_given_z0, eps, 1.0 - eps)

    log_L1 = torch.log(p_y_given_z1).sum(dim=1, keepdim=True)  # (B,1,...)
    log_L0 = torch.log(p_y_given_z0).sum(dim=1, keepdim=True)

    log_pi     = np.log(pi + eps)
    log_1_minus_pi = np.log(1.0 - pi + eps)

    log_p1 = log_pi     + log_L1
    log_p0 = log_1_minus_pi + log_L0

    log_ratio = torch.clamp(log_p0 - log_p1, -50.0, 50.0)
    q = 1.0 / (1.0 + torch.exp(log_ratio))

    return torch.clamp(q, eps, 1.0 - eps)


def compute_q_from_readers_and_net_probs(s, 
    masks, sens, spec, eps=1e-6
):
    """
    Compute posterior q_i = p(Z=1 | X, Y) per voxel for a batch.

    s:     network prior p(Z=1|X), shape (B, 1, *spatial)
    masks: reader labels Y_{ir}, shape (B, R, *spatial), expected 0/1
    sens:  shape (R,)
    spec:  shape (R,)

    Returns:
      q: shape (B, 1, *spatial)
    """
    device = s.device
    sens = sens.to(device)
    spec = spec.to(device)

    # Ensure masks are 0/1
    Y = (masks > 0.5).float()  # (B,R,...)

    spatial_dims = s.shape[2:]
    R = Y.shape[1]

    # Ensure prior s is in (eps, 1-eps)
    s = torch.clamp(s, eps, 1.0 - eps)

    # Broadcast sens/spec: (1,R,1,1,...) to match (B,R,...)
    sens_r = sens.view(1, R, *([1] * len(spatial_dims)))
    spec_r = spec.view(1, R, *([1] * len(spatial_dims)))

    # p(Y_r | Z=1) and p(Y_r | Z=0)
    p_y_given_z1 = Y * sens_r + (1.0 - Y) * (1.0 - sens_r)
    p_y_given_z0 = Y * (1.0 - spec_r) + (1.0 - Y) * spec_r

    # Clamp to avoid log of 0 or negative
    p_y_given_z1 = torch.clamp(p_y_given_z1, eps, 1.0 - eps)
    p_y_given_z0 = torch.clamp(p_y_given_z0, eps, 1.0 - eps)

    # Log-likelihoods
    log_p_y_given_z1 = torch.log(p_y_given_z1)
    log_p_y_given_z0 = torch.log(p_y_given_z0)

    log_p_y_given_z1 = log_p_y_given_z1.sum(dim=1, keepdim=True)  # (B,1,...)
    log_p_y_given_z0 = log_p_y_given_z0.sum(dim=1, keepdim=True)

    # Priors from network
    log_prior1 = torch.log(s) 
    log_prior0 = torch.log(1.0 - s)

    log_p1 = log_prior1 + log_p_y_given_z1   # log p(Y,Z=1 | X)
    log_p0 = log_prior0 + log_p_y_given_z0   # log p(Y,Z=0 | X)

    # Numerically stable posterior:
    # q = p1 / (p1 + p0) = 1 / (1 + exp(log_p0 - log_p1))
    log_ratio = log_p0 - log_p1
    log_ratio = torch.clamp(log_ratio, min=-50.0, max=50.0)
    q = 1.0 / (1.0 + torch.exp(log_ratio))

    q = torch.clamp(q, eps, 1.0 - eps)

    return q



@torch.no_grad()
def update_reader_params_epoch_streaming(
    model,
    loader,
    sens: torch.Tensor,   # (R,)
    spec: torch.Tensor,   # (R,)
    device: torch.device,
    eps: float = 1e-8,
):
    model.eval()

    # Accumulate per-reader expected counts on GPU (small tensors)
    R = sens.numel()
    TP = torch.zeros(R, device=device, dtype=torch.float64)
    FN = torch.zeros(R, device=device, dtype=torch.float64)
    TN = torch.zeros(R, device=device, dtype=torch.float64)
    FP = torch.zeros(R, device=device, dtype=torch.float64)

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)  # (B,C,...) or (C,...)
        masks  = batch["mask"].to(device, non_blocking=True)   # (B,R,...) or (R,...)

        if images.dim() == 3:  # (C,H,W) -> (1,C,H,W)
            images = images.unsqueeze(0)
        if masks.dim() == 3:   # (R,H,W) -> (1,R,H,W)
            masks = masks.unsqueeze(0)

        logits = model(images)
        s = torch.sigmoid(logits)

        # q: voxelwise posterior of latent mask
        q = compute_q_from_readers_and_net_probs(s, masks, sens, spec)
        # expected shape either (B,1,...) or (B,...)
        if q.dim() == masks.dim() - 1:
            q = q.unsqueeze(1)            # -> (B,1,...)
        if q.size(1) != 1:
            raise ValueError(f"Expected q to have channel=1, got shape {tuple(q.shape)}")

        # y: (B,R,...) in {0,1}
        y = masks.to(torch.float32)

        # Broadcast q over readers: (B,1,...) -> (B,R,...)
        qR = q.expand(y.shape[0], y.shape[1], *y.shape[2:])

        # Sum over all dims except reader dim=1
        sum_dims = tuple(d for d in range(y.dim()) if d != 1)

        TP += (qR * y).sum(dim=sum_dims)
        FN += (qR * (1.0 - y)).sum(dim=sum_dims)
        TN += ((1.0 - qR) * (1.0 - y)).sum(dim=sum_dims)
        FP += ((1.0 - qR) * y).sum(dim=sum_dims)

    sens_new = (TP / (TP + FN + eps)).to(dtype=torch.float32)
    spec_new = (TN / (TN + FP + eps)).to(dtype=torch.float32)

    return sens_new, spec_new


# ===========================
# Train loop (Deep EM)
# ===========================
def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--phase", type=str, required=True)
    parser.add_argument("--data_path_test", type=str, default=None)
    parser.add_argument("--test_loso", action="store_true")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--test_epoch", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--spatial_dims", type=int, default=3)  # 2 or 3
    parser.add_argument("--in_channels", type=int, default=3)
    parser.add_argument("--lambda_bce", type=float, default=0.2)
    parser.add_argument("--em_outer_iters", type=int, default=3)
    parser.add_argument("--ckpt", type=str, default="deep_em_safeseg.pth")
    parser.add_argument("--gpu", type=str, default="0")
    return parser.parse_args()

def main(args):
   
    # os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Datasets
    train_ds = HierEMDataset(
    data_path=args.data_path,
    phase="train",
    transform=make_train_transform_3d(),
    mimic_R=False,
    mask_reduce="reader",      # or "vote"
    reader_index=0,
    )
    if args.test_loso:
        phase = "loso"
    else:
        phase = "test"
    val_path=args.data_path_test if args.data_path_test is not None else args.data_path
    val_ds = HierEMDataset(
        data_path=val_path,
        phase=phase,
        transform=make_val_transform_3d(),
        mimic_R=False,
        mask_reduce="reader",      # or "vote"
    reader_index=0,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=1,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=1,
        pin_memory=True,
    )

    num_readers = 1
    
    # Model
    model = get_unet(
        spatial_dims=args.spatial_dims,
        in_channels=args.in_channels,
        out_channels=1,  # one channel: p(Z=1|X)
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    criterion = SoftDiceBCELoss(lambda_bce=args.lambda_bce)
    validation_criterion = SoftDiceBCELoss(lambda_bce=0.0)
    # Initialise reader parameters
    sens, spec = init_reader_params(num_readers, device)

    best_val_loss = float("inf")
    best_val_loss = float("inf")

    for em_iter in range(args.em_outer_iters):
        
        # --------------------------------------------------
        # 2) Inner loop: train network with fixed sens/spec
        # --------------------------------------------------
        for epoch in range(1, args.epochs + 1):
            model.train()
            running_train_loss = 0.0

            for i, batch in enumerate(train_loader):
                images = batch["image"].to(device)  # (B,C,...)
                masks = batch["mask"].to(device)    # (B,R,...)
                if images.dim() == 3:
                    images = images.unsqueeze(0)
                if masks.dim() == 3:
                    masks = masks.unsqueeze(0)

                optimizer.zero_grad()

                logits = model(images)
                s = torch.sigmoid(logits)

                # recompute q using current sens/spec (fixed within this EM iteration)
                # q = compute_q_from_readers_and_net_probs(s, masks, sens, spec)
                q = compute_q_from_readers_only(masks, sens, spec)

                # mixed loss: EM soft label + reader 0
                eta = sigmoid_ramp(epoch, args.epochs + 1)  # e.g. ramp 0->0.5
                loss = eta*criterion(s, q) + (1-eta)* criterion(s, masks[:, 0:1, ...])
                loss.backward()
                optimizer.step()

                running_train_loss += loss.item() * images.size(0)
                if (i + 1) % 50 == 0:
                    print(f'segmentation epoch {i+1} / {len(train_loader)} batch loss: {loss.item():.4f}')
            train_loss = running_train_loss / len(train_loader.dataset)

            # Optional: visualise one slice
            # (here just using last batch s,q for brevity)
            # cv2.imwrite(
            #     "s.png",
            #     np.concatenate(
            #         [
            #             s[0, 0, :, :, 32].detach().cpu().numpy() * 255,
            #             q[0, 0, :, :, 32].detach().cpu().numpy() * 255,
            #         ],
            #         axis=1,
            #     ),
            # )


            # --------------------------
            # Validation (net only)
            # --------------------------
            if epoch % args.test_epoch== 0:
                model.eval()
                running_val_loss = 0.0
                with torch.no_grad():
                    for batch in val_loader:
                        images = batch["image"].to(device)
                        masks = batch["mask"].to(device)

                        if images.dim() == 3:
                            images = images.unsqueeze(0)
                        if masks.dim() == 3:
                            masks = masks.unsqueeze(0)

                        logits = model(images)
                        s = torch.sigmoid(logits)

                        # you chose to validate vs reader 0 only
                        val_loss = validation_criterion(s, masks)
                        running_val_loss += val_loss.item() * images.size(0)

                val_loss = running_val_loss / len(val_loader.dataset)

                print(
                f"[EM {em_iter + 1}/{args.em_outer_iters}] "
                f"Epoch {epoch:03d} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                f"sens={sens.cpu().numpy()} | spec={spec.cpu().numpy()}"
                )

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    torch.save(
                    {
                        "epoch": epoch,
                        "em_iter": em_iter,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "sens": sens,
                        "spec": spec,
                        "val_loss": val_loss,
                    },
                    args.ckpt,
                    )
                    print(f"  -> New best model saved to {args.ckpt}")

        print(f"==== EM outer iteration {em_iter + 1}/{args.em_outer_iters} ====")

        # --------------------------------------------------
        # 1) E-step + M-step for readers (sens/spec update)
        #    (model is frozen here)
        # --------------------------------------------------
        model.eval()
        sens, spec = update_reader_params_epoch_streaming(
            model,
            train_loader,
            sens,
            spec,
            device,
        )
        
        print(f"  [EM {em_iter + 1}] updated sens={sens.cpu().numpy()} | spec={spec.cpu().numpy()}")


def test(args, ckpt, val_loader, save_logs):
    from evaluation import validate_hier_em, print_validation_report
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_unet(
        spatial_dims=args.spatial_dims,
        in_channels=args.in_channels,
        out_channels=1,  # one channel: p(Z=1|X)
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    res = validate_hier_em(model, val_loader, device, save_logs=save_logs)
    print_validation_report(res)
     
if __name__ == "__main__":
    args = parse_args()
    if args.phase == "train":
        main(args)
    elif args.phase == "test":
        if args.test_loso:
            data_phase = "loso"
        else:
            data_phase = "test"
        ckpt = torch.load(args.ckpt, map_location='cpu', weights_only=True)
        val_path=args.data_path_test if args.data_path_test is not None else args.data_path
        val_ds = HierEMDataset(
        data_path=val_path,
        phase=data_phase,
        transform=make_val_transform_3d(),
        mimic_R=False,
        mask_reduce="reader",      # or "vote"
        reader_index=0,
        )
        print(f"Testing path {val_path}, including cases: {len(val_ds)}, ckpt: {args.ckpt}")
        val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=1,
        pin_memory=True,
        )
        test(args, ckpt, val_loader, save_logs=True)
