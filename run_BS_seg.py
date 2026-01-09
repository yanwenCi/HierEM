import os
import argparse
from re import T
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from dataloaders import MultiReaderDataset
from multiset_dataloader import HierEMDataset, make_train_transform_3d, make_val_transform_3d
from utils import dice_ce_loss, dice_loss
import cv2
import numpy as np
from utils import get_unet, sigmoid_ramp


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
        self.bce = nn.BCEWithLogitsLoss()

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
# Train loop (Deep EM)
# ===========================
def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--data_path_test", type=str, default=None)
    parser.add_argument("--phase", type=str, required=True)

    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--epochs_test", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--spatial_dims", type=int, default=3)  # 2 or 3
    parser.add_argument("--in_channels", type=int, default=3)
    parser.add_argument("--lambda_bce", type=float, default=0.5)
    parser.add_argument("--em_outer_iters", type=int, default=3)
    parser.add_argument("--ckpt", type=str, default="checkpoints/CNN_seg.pth")
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--test_loso", action="store_true")
    return parser.parse_args()



def main(args):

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

    best_val_loss = float("inf")
    best_val_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_train_loss = 0.0

        for batch in train_loader:
            x = batch["image"].to(device)
            y = batch["mask"].to(device)
            case_id = batch["case_id"].to(device).long()
            site_id = batch["site_id"].to(device).long()


            if x.dim() == 3:
                x = x.unsqueeze(0)
            if y.dim() == 3:
                y = y.unsqueeze(0)

            optimizer.zero_grad()

            logits = model(x)
            p=torch.sigmoid(logits).detach()
            lam = sigmoid_ramp(epoch, args.epochs+1)                # e.g. ramp 0->0.5
            y_soft = (1 - lam) * y + lam * p

                   
            loss =  criterion(logits, y_soft)
            loss.backward()
            optimizer.step()

            running_train_loss += loss.item() * x.size(0)

        train_loss = running_train_loss / len(train_loader.dataset)
        print(f"Epoch {epoch:03d} | train_loss={train_loss:.4f}")
            # Optional: visualise one slice
            # (here just using last batch s,q for brevity)
        # cv2.imwrite(
        #         "s.png",
        #         np.concatenate(
        #             [
        #                 s[0, 0, :, :, 32].detach().cpu().numpy() * 255,
        #                 q[0, 0, :, :, 32].detach().cpu().numpy() * 255,
        #             ],
        #             axis=1,
        #         ),
        #     )


            # --------------------------
            # Validation (net only)
            # --------------------------
        if epoch % args.epochs_test == 0:
            model.eval()
            running_val_loss = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    x = batch["image"].to(device)
                    y = batch["mask"].to(device)

                    if x.dim() == 3:
                        x = x.unsqueeze(0)
                    if y.dim() == 3:
                        y = y.unsqueeze(0)

                    logits = model(x)
                    s = torch.sigmoid(logits)

                    # you chose to validate vs reader 0 only
                    val_loss = validation_criterion(s, y)
                    running_val_loss += val_loss.item() * x.size(0)

            val_loss = running_val_loss / len(val_loader.dataset)

            print(
                f"Epoch {epoch:03d} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} "
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "val_loss": val_loss,
                    },
                    args.ckpt,
                )
                print(f"  -> New best model saved to {args.ckpt}")

       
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
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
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
        print(f"Testing path {val_path}, including cases: {len(val_ds)}")
        val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=1,
        pin_memory=True,
        )
        test(args, ckpt, val_loader, save_logs=args.ckpt.split('/')[-1].split('.')[0]+f"_{data_phase}")
