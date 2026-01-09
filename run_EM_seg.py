import os
import argparse
from re import T
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from dataloaders import MultiReaderDataset
import cv2
import numpy as np
from utils import get_unet
from multiset_dataloader import HierEMDataset, make_train_transform_3d, make_val_transform_3d

# ===========================
# Model
# ===========================



# ===========================
# Loss
# ===========================
class SoftDiceBCELoss(nn.Module):
    """
    Dice + BCE with soft labels.
    preds: (B,1,...), in (0,1)
    targets: (B,1,...), in [0,1]
    """

    def __init__(self, lambda_bce=0.5, smooth=1e-6):
        super().__init__()
        self.lambda_bce = lambda_bce
        self.smooth = smooth
        self.bce = nn.BCELoss()

    def forward(self, preds, targets):
        # preds, targets: (B,1, *spatial)
        assert preds.shape == targets.shape, "Mismatch shapes for preds/targets."

        B = preds.shape[0]
        # flatten spatial dims
        preds_flat = preds.view(B, 1, -1)
        targets_flat = targets.view(B, 1, -1)

        intersection = (preds_flat * targets_flat).sum(-1)
        sum_p = preds_flat.sum(-1)
        sum_t = targets_flat.sum(-1)

        dice = (2.0 * intersection + self.smooth) / (sum_p + sum_t + self.smooth)
        dice_loss = 1.0 - dice.mean()
        # print(preds.max(), preds.min(), targets.max(), targets.min())
        if self.lambda_bce > 0:
            bce_loss = self.bce(preds, targets)
        else:
            bce_loss = 0.0
        return dice_loss + self.lambda_bce * bce_loss


# ===========================
# Deep-EM core
# ===========================
def init_reader_params(num_readers):
    """
    Initialise sensitivities and specificities for each reader.
    """
    # reasonable starting guess
    sens = torch.full((num_readers,), 0.9, dtype=torch.float32)
    spec = torch.full((num_readers,), 0.9, dtype=torch.float32)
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



def update_reader_params_epoch(
    sens, spec, q_batches, mask_batches, eps=1e-6
):
    """
    Given lists of (q, masks) from an epoch,
    update reader sensitivities/specificities using expected counts.

    q_batches: list of q tensors, each shape (B,1,*)
    mask_batches: list of masks tensors, each shape (B,R,*)
    """
    # accumulate on CPU for stability
    # convert to numpy (or keep as torch CPU tensors)
    with torch.no_grad():
        # initialize sums
        sum_TP = None
        sum_TN = None
        sum_P = 0.0
        sum_N = 0.0
        R = sens.shape[0]

        for q, masks in zip(q_batches, mask_batches):
            # q: (B,1,*), masks: (B,R,*)
            q_cpu = q.detach().cpu()
            masks_cpu = masks.detach().cpu()

            B = q_cpu.shape[0]
            spatial = q_cpu.shape[2:]
            V = int(torch.tensor(spatial).prod().item())

            # reshape
            q_flat = q_cpu.view(B, 1, V)         # (B,1,V)
            Y_flat = masks_cpu.view(B, R, V)     # (B,R,V)

            # sum over batch and spatial
            # expected positives P = sum_i q_i
            P = q_flat.sum()
            N = (1.0 - q_flat).sum()

            # expected TP for each reader r: sum_i q_i Y_{ir}
            # (B,R,V)
            TP = (q_flat * Y_flat).sum(dim=(0, 2))  # (R,)
            TN = ((1.0 - q_flat) * (1.0 - Y_flat)).sum(dim=(0, 2))  # (R,)

            if sum_TP is None:
                sum_TP = TP
                sum_TN = TN
            else:
                sum_TP += TP
                sum_TN += TN

            sum_P += P
            sum_N += N

        # compute new params
        sens_new = sum_TP / (sum_P + eps)
        spec_new = sum_TN / (sum_N + eps)

        # clamp
        sens_new = torch.clamp(sens_new, 1e-3, 1.0 - 1e-3)
        spec_new = torch.clamp(spec_new, 1e-3, 1.0 - 1e-3)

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
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--spatial_dims", type=int, default=3)  # 2 or 3
    parser.add_argument("--in_channels", type=int, default=3)
    parser.add_argument("--lambda_bce", type=float, default=0.5)
    parser.add_argument("--em_outer_iters", type=int, default=3)
    parser.add_argument("--ckpt", type=str, default="deep_em_safeseg.pth")
    parser.add_argument("--gpu", type=str, default="0")
    return parser.parse_args()


# def main():
#     args = parse_args()
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#     # Datasets
#     train_ds = MultiReaderDataset(args.data_path, 'train', mimic_R=True)
#     val_ds = MultiReaderDataset(args.data_path, 'val', mimic_R=True)

#     train_loader = DataLoader(
#         train_ds,
#         batch_size=args.batch_size,
#         shuffle=True,
#         num_workers=4,
#         pin_memory=True,
#     )
#     val_loader = DataLoader(
#         val_ds,
#         batch_size=1,
#         shuffle=False,
#         num_workers=2,
#         pin_memory=True,
#     )

#     # Inspect one sample to know num_readers
#     sample_img, sample_masks = train_ds[0]
#     # sample_masks: (R, H, W, D)
#     num_readers = sample_masks.shape[0]

#     # Model
#     model = get_unet(
#         spatial_dims=args.spatial_dims,
#         in_channels=args.in_channels,
#         out_channels=1,  # one channel: p(Z=1|X)
#     ).to(device)

#     optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
#     criterion = SoftDiceBCELoss(lambda_bce=args.lambda_bce)
#     validation_criterion = SoftDiceBCELoss(lambda_bce=0.0)
#     # Initialise reader parameters
#     sens, spec = init_reader_params(num_readers)

#     best_val_loss = float("inf")

    # # Outer EM iterations (on top of normal epochs)
    # for em_iter in range(args.em_outer_iters):
    #     print(f"==== EM outer iteration {em_iter+1}/{args.em_outer_iters} ====")

    #     for epoch in range(1, args.epochs + 1):
    #         model.train()
    #         running_train_loss = 0.0

    #         # store q and masks to update reader params at end of epoch
    #         q_batches = []
    #         mask_batches = []

    #         for images, masks in train_loader:
    #             images = images.to(device)  # (B,C,...)
    #             masks = masks.to(device)    # (B,R,...)

    #             # ensure images have shape (B,C,...) and masks (B,R,...)
    #             if images.dim() == 3:  # (C,H,W) -> (B=1,C,H,W)
    #                 images = images.unsqueeze(0)
    #             if masks.dim() == 3:   # (R,H,W) -> (B=1,R,H,W)
    #                 masks = masks.unsqueeze(0)

    #             optimizer.zero_grad()

    #             logits = model(images)   # (B,1,...)
    #             s = torch.sigmoid(logits)

    #             # Compute q = p(Z=1 | X,Y)
    #             q = compute_q_from_readers_and_net_probs(s, masks, sens, spec)
    #             # q = compute_q_from_readers_only(masks, sens, spec)
    #             # q=torch.mean(masks,dim=1,keepdim=True)
    #             # Loss: network tries to match q
    #             # print(s.shape, q.shape, np.unique(s.cpu().detach().numpy()), np.unique(q.cpu().detach().numpy()))
    #             # print(s.shape, masks[:,0:1,...].shape)
                
    #             loss = 0.1*criterion(s, q) + 0.9*criterion(s, masks[:,0:1,...])
    #             loss.backward()
    #             optimizer.step()

    #             running_train_loss += loss.item() * images.size(0)

    #             q_batches.append(q.detach())
    #             mask_batches.append(masks.detach())

    #         train_loss = running_train_loss / len(train_loader.dataset)

    #         # Update reader params at end of epoch using all q + masks
    #         if epoch % 1 == 0:
    #             cv2.imwrite('s.png', np.concatenate([s[0,0,:,:,32].detach().cpu().numpy()*255,q[0,0,:,:,32].detach().cpu().numpy()*255],axis=1))
        
    #             sens, spec = update_reader_params_epoch(sens, spec, q_batches, mask_batches)

    #         # Validation (just compare to simple mean of readers or q? Here use q from readers only)
    #         model.eval()
    #         running_val_loss = 0.0
    #         with torch.no_grad():
    #             for images, masks in val_loader:
    #                 images = images.to(device)
    #                 masks = masks.to(device)

    #                 if images.dim() == 3:
    #                     images = images.unsqueeze(0)
    #                 if masks.dim() == 3:
    #                     masks = masks.unsqueeze(0)

    #                 logits = model(images)
    #                 s = torch.sigmoid(logits)

    #                 # for validation loss, we can use EM posterior with current sens/spec
    #                 # q_val = compute_q_from_readers_and_net_probs(s, masks, sens, spec)
    #                 val_loss = validation_criterion(s, masks[:,0:1,...])
    #                 running_val_loss += val_loss.item() * images.size(0)

    #         val_loss = running_val_loss / len(val_loader.dataset)

    #         print(
    #             f"[EM {em_iter+1}/{args.em_outer_iters}] "
    #             f"Epoch {epoch:03d} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
    #             f"sens={sens.numpy()} | spec={spec.numpy()}"
    #         )

    #         # Save best
    #         if val_loss < best_val_loss:
    #             best_val_loss = val_loss
    #             torch.save(
    #                 {
    #                     "epoch": epoch,
    #                     "em_iter": em_iter,
    #                     "model_state_dict": model.state_dict(),
    #                     "optimizer_state_dict": optimizer.state_dict(),
    #                     "sens": sens,
    #                     "spec": spec,
    #                     "val_loss": val_loss,
    #                 },
    #                 args.ckpt,
    #             )
    #             print(f"  -> New best model saved to {args.ckpt}")

def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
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
    sens, spec = init_reader_params(num_readers)

    best_val_loss = float("inf")
    best_val_loss = float("inf")

    for em_iter in range(args.em_outer_iters):
        
        # --------------------------------------------------
        # 2) Inner loop: train network with fixed sens/spec
        # --------------------------------------------------
        for epoch in range(1, args.epochs + 1):
            model.train()
            running_train_loss = 0.0

            for batch in train_loader:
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
                loss = 0.1*criterion(s, q) + 0.9 * criterion(s, masks[:, 0:1, ...])
                loss.backward()
                optimizer.step()

                running_train_loss += loss.item() * images.size(0)

            train_loss = running_train_loss / len(train_loader.dataset)

            # Optional: visualise one slice
            # (here just using last batch s,q for brevity)
            cv2.imwrite(
                "s.png",
                np.concatenate(
                    [
                        s[0, 0, :, :, 32].detach().cpu().numpy() * 255,
                        q[0, 0, :, :, 32].detach().cpu().numpy() * 255,
                    ],
                    axis=1,
                ),
            )


            # --------------------------
            # Validation (net only)
            # --------------------------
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
                    val_loss = validation_criterion(s, masks[:, 0:1, ...])
                    running_val_loss += val_loss.item() * images.size(0)

            val_loss = running_val_loss / len(val_loader.dataset)

            print(
                f"[EM {em_iter + 1}/{args.em_outer_iters}] "
                f"Epoch {epoch:03d} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                f"sens={sens.numpy()} | spec={spec.numpy()}"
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
        q_batches = []
        mask_batches = []

        with torch.no_grad():
            for images, masks in train_loader:
                images = images.to(device)
                masks = masks.to(device)  # (B,R,...)

                if images.dim() == 3:
                    images = images.unsqueeze(0)
                if masks.dim() == 3:
                    masks = masks.unsqueeze(0)

                logits = model(images)
                s = torch.sigmoid(logits)

                # E-step: compute q with current sens/spec
                q = compute_q_from_readers_and_net_probs(s, masks, sens, spec)
                # or: q = compute_q_from_readers_only(masks, sens, spec)

                q_batches.append(q.detach().cpu())
                mask_batches.append(masks.detach().cpu())

        # M-step: update reader parameters once per EM outer iteration
        sens, spec = update_reader_params_epoch(sens, spec, q_batches, mask_batches)
        print(f"  [EM {em_iter + 1}] updated sens={sens.numpy()} | spec={spec.numpy()}")

if __name__ == "__main__":
    main()
