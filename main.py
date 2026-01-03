import os
import math
import argparse
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

try:
    from monai.networks.nets import UNet
    MONAI_AVAILABLE = True
except Exception:
    MONAI_AVAILABLE = False

# -----------------------------
# Data
# -----------------------------
class TwoReaderVolumeDataset(Dataset):
    """
    Expects a list of cases; for each case: image path X, reader1 label path L1, reader2 label path L2.
    Arrays are loaded as torch tensors in shape (1, D, H, W) with values in {0,1} for labels.
    Replace the stubbed load_nifti() with your preferred loader (nibabel/monai).
    """
    def __init__(self, items: List[Tuple[str, str, str]], dtype=torch.float32):
        super().__init__()
        self.items = items
        self.dtype = dtype

    def __len__(self):
        return len(self.items)

    def _load_nifti(self, path):
        import nibabel as nib
        img = nib.load(path)
        arr = img.get_fdata()
        # (X,Y,Z) -> (Z,Y,X) to align with many 3D nets; keep consistent across all I/O
        arr = torch.from_numpy(arr.transpose(2,1,0)).unsqueeze(0)  # (1, D, H, W)
        return arr

    def __getitem__(self, idx):
        x_path, l1_path, l2_path = self.items[idx]
        x = self._load_nifti(x_path).to(self.dtype)
        l1 = (self._load_nifti(l1_path) > 0).to(torch.float32)
        l2 = (self._load_nifti(l2_path) > 0).to(torch.float32)
        return x, l1, l2

# -----------------------------
# Network: latent truth + confusion heads
# -----------------------------
class UNetBackbone(nn.Module):
    """Minimal UNet wrapper exposing features + final logit."""
    def __init__(self, in_ch=3, base_ch=32):
        super().__init__()
        if MONAI_AVAILABLE:
            self.net = UNet(
                spatial_dims=3,
                in_channels=in_ch,
                out_channels=1,
                channels=(base_ch, base_ch*2, base_ch*4, base_ch*8),
                strides=(2,2,2),
                num_res_units=2,
            )
            # For simplicity, we reuse the last feature via a 1x1; in MONAI UNet we don't directly get intermediate feats.
            self.feat_head = nn.Conv3d(1, base_ch, 1)
        else:
            # Fallback tiny conv net if MONAI not installed
            self.net = nn.Sequential(
                nn.Conv3d(in_ch, base_ch, 3, padding=1), nn.InstanceNorm3d(base_ch), nn.LeakyReLU(inplace=True),
                nn.Conv3d(base_ch, base_ch, 3, padding=1), nn.InstanceNorm3d(base_ch), nn.LeakyReLU(inplace=True),
                nn.Conv3d(base_ch, 1, 1)
            )
            self.feat_head = nn.Conv3d(1, base_ch, 1)

    def forward(self, x):
        logit = self.net(x)  # (B,1,D,H,W)
        feat = self.feat_head(logit)  # (B,C,D,H,W) light proxy features
        return feat, logit

class CrowdSeg2Reader(nn.Module):
    """
    Fully probabilistic 2-reader model:
      - seg backbone predicts latent logit -> pi = sigmoid(logit)
      - per-reader confusion heads produce s_a(v), t_a(v) in (0,1)
      - scalar mode: learn global parameters instead of maps
    """
    def __init__(self, in_ch=3, base_ch=32, spatial_confusion=True):
        super().__init__()
        self.backbone = UNetBackbone(in_ch=in_ch, base_ch=base_ch)
        self.spatial_confusion = spatial_confusion

        if spatial_confusion:
            C = base_ch
            self.s1 = nn.Sequential(nn.Conv3d(C, C//2, 1), nn.LeakyReLU(True), nn.Conv3d(C//2, 1, 1))
            self.t1 = nn.Sequential(nn.Conv3d(C, C//2, 1), nn.LeakyReLU(True), nn.Conv3d(C//2, 1, 1))
            self.s2 = nn.Sequential(nn.Conv3d(C, C//2, 1), nn.LeakyReLU(True), nn.Conv3d(C//2, 1, 1))
            self.t2 = nn.Sequential(nn.Conv3d(C, C//2, 1), nn.LeakyReLU(True), nn.Conv3d(C//2, 1, 1))
        else:
            # Global scalars (initialized toward reasonable priors)
            def make_param(init):
                p = nn.Parameter(torch.tensor([math.log(init/(1-init))], dtype=torch.float32))
                return p
            self.s1_logit = make_param(0.8)
            self.t1_logit = make_param(0.8)
            self.s2_logit = make_param(0.8)
            self.t2_logit = make_param(0.8)

    def forward(self, x):
        feat, logit = self.backbone(x)
        pi = torch.sigmoid(logit)
        if self.spatial_confusion:
            s1 = torch.sigmoid(self.s1(feat))
            t1 = torch.sigmoid(self.t1(feat))
            s2 = torch.sigmoid(self.s2(feat))
            t2 = torch.sigmoid(self.t2(feat))
        else:
            # broadcast scalars to volume
            B, _, D, H, W = pi.shape
            def sig(p):
                return torch.sigmoid(p).view(1,1,1,1,1).expand(B,1,D,H,W)
            s1, t1, s2, t2 = sig(self.s1_logit), sig(self.t1_logit), sig(self.s2_logit), sig(self.t2_logit)
        return pi, (s1, t1, s2, t2)

# -----------------------------
# Loss components (negative ELBO pieces)
# -----------------------------

def crowd_negloglik(pi, L, s, t, eps=1e-6):
    """Expected NLL under q(Z)=Bern(pi) for one reader.
    L: observed {0,1} tensor, same shape as pi.
    s,t in (0,1).
    """
    pL_z0 = torch.where(L>0.5, 1-t, t).clamp(eps, 1-eps)
    pL_z1 = torch.where(L>0.5, s, 1-s).clamp(eps, 1-eps)
    nll = -((1-pi) * torch.log(pL_z0) + pi * torch.log(pL_z1))
    return nll


def entropy(pi, eps=1e-6):
    pi = pi.clamp(eps, 1-eps)
    return -(pi*torch.log(pi) + (1-pi)*torch.log(1-pi))


def grad_smoothness(x):
    # simple TV-like L2 on gradients for spatial maps
    dx = x[:, :, 1:, :, :] - x[:, :, :-1, :, :]
    dy = x[:, :, :, 1:, :] - x[:, :, :, :-1, :]
    dz = x[:, :, :, :, 1:] - x[:, :, :, :, :-1]
    return (dx.pow(2).mean() + dy.pow(2).mean() + dz.pow(2).mean())


def logit_pull(x, target=0.8):
    tlog = math.log(target/(1-target))
    x = x.clamp(1e-4, 1-1e-4)
    return (torch.logit(x) - tlog)**2

# -----------------------------
# Training loop (minimal)
# -----------------------------

def train_epoch(model, loader, opt, device, lam_ent=1e-3, lam_reg=1e-3, spatial_confusion=True):
    model.train()
    total = 0.0
    for x, l1, l2 in loader:
        x, l1, l2 = x.to(device), l1.to(device), l2.to(device)
        opt.zero_grad()
        pi, (s1, t1, s2, t2) = model(x)
        loss = crowd_negloglik(pi, l1, s1, t1).mean() + crowd_negloglik(pi, l2, s2, t2).mean()
        reg = lam_ent * entropy(pi).mean()
        if spatial_confusion:
            reg = reg + lam_reg * (grad_smoothness(s1) + grad_smoothness(t1) + grad_smoothness(s2) + grad_smoothness(t2))
            reg = reg + 1e-3 * (logit_pull(s1).mean() + logit_pull(t1).mean() + logit_pull(s2).mean() + logit_pull(t2).mean())
        else:
            # In scalar mode, add mild priors by pulling toward 0.8
            reg = reg + 1e-2 * (logit_pull(s1).mean() + logit_pull(t1).mean() + logit_pull(s2).mean() + logit_pull(t2).mean())
        total_loss = loss + reg
        total_loss.backward()
        opt.step()
        total += total_loss.item() * x.size(0)
    return total / len(loader.dataset)


def eval_epoch(model, loader, device):
    model.eval()
    import numpy as np
    dices = []
    with torch.no_grad():
        for x, l1, l2 in loader:
            x = x.to(device)
            pi, _ = model(x)
            pred = (pi > 0.5).float()
            # report Dice vs each reader for sanity (not the final objective)
            def dice(a,b,eps=1e-6):
                inter = (a*b).sum().item()
                return (2*inter)/(a.sum().item()+b.sum().item()+eps)
            dices.append([
                dice(pred.cpu(), l1, 1e-6),
                dice(pred.cpu(), l2, 1e-6)
            ])
    if len(dices)==0:
        return 0.0, 0.0
    m = torch.tensor(dices).float().mean(0)
    return m[0].item(), m[1].item()

# -----------------------------
# CLI (example)
# -----------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--list', type=str, required=False, help='Path to a txt/csv with triples: img,l1,l2')
    parser.add_argument('--batch', type=int, default=1)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--in_ch', type=int, default=3)
    parser.add_argument('--base_ch', type=int, default=32)
    parser.add_argument('--spatial_confusion', action='store_true')
    args = parser.parse_args()

    # Example dataset construction; replace with your loader
    items = []
    if args.list and os.path.exists(args.list):
        with open(args.list) as f:
            for line in f:
                line = line.strip()
                if not line: continue
                img,l1,l2 = line.split(',')
                items.append((img,l1,l2))
    else:
        raise SystemExit('Provide --list img,l1,l2 file.')

    ds = TwoReaderVolumeDataset(items)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=2)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = CrowdSeg2Reader(in_ch=args.in_ch, base_ch=args.base_ch, spatial_confusion=args.spatial_confusion).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    for ep in range(1, args.epochs+1):
        tr = train_epoch(model, dl, opt, device, spatial_confusion=args.spatial_confusion)
        d1, d2 = eval_epoch(model, dl, device)
        print(f"Epoch {ep:03d}: loss={tr:.4f} Dice_vs_R1={d1:.3f} Dice_vs_R2={d2:.3f}")

if __name__ == '__main__':
    main()
