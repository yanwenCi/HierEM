import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import os
import random

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt
from monai.utils import set_determinism

# You can replace this with your own UNet if you don’t want MONAI
try:
    from monai.networks.nets import UNet
    HAS_MONAI = True
except ImportError:
    HAS_MONAI = False
    print("MONAI not found, please install it or replace UNet with your own model.")



def get_unet(spatial_dims, in_channels, out_channels,
              features=[32*2**i for i in range(5)],
              seed: int = 42) -> nn.Module:
    if not HAS_MONAI:
        raise RuntimeError("MONAI not available. Replace get_unet with your own model.")
    set_determinism(seed=seed)
    model = UNet(
        spatial_dims=spatial_dims,
        in_channels=in_channels,
        out_channels=out_channels,
        channels=features,
        strides=(2, 2, 2, 2),
        num_res_units=2,
        act=("LeakyReLU", {"negative_slope": 0.1, "inplace": True}),
        norm=("instance", {"affine": True}),
        bias=True,
    )
    return model

def dice_loss(p: torch.Tensor, y: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    p = torch.sigmoid(p)
    intersection = (p * y).sum(dim=list(range(1, p.ndim)))
    union = p.sum(dim=list(range(1, p.ndim))) + y.sum(dim=list(range(1, p.ndim)))
    dice = 1 - (2 * intersection + eps) / (union + eps)
    return dice.mean()

def dice_ce_loss(p: torch.Tensor, y: torch.Tensor, eps: float = 1e-6, alpha: float = 0.5) -> torch.Tensor:
    p = torch.sigmoid(p)
    intersection = (p * y).sum(dim=list(range(1, p.ndim)))
    union = p.sum(dim=list(range(1, p.ndim))) + y.sum(dim=list(range(1, p.ndim)))
    dice = 1 - (2 * intersection + eps) / (union + eps)
    dice_loss = dice.mean()
    ce = F.binary_cross_entropy(p, y)
    return alpha*dice_loss + (1 - alpha)*ce

def sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))

def sigmoid_ramp(t: int, T: int, max_val: float = 0.5, k: float = 10.0) -> float:
       # t in [0, T]
    x = t / T
    s_t = sigmoid(k * (x - 0.5))
    s_0 = sigmoid(k * (0.0 - 0.5))
    s_T = sigmoid(k * (1.0 - 0.5))
    return max_val * (s_t - s_0) / (s_T - s_0) 


def _surface(mask: np.ndarray) -> np.ndarray:
    """
    Extract a 1-voxel-thick surface/boundary of a binary mask.
    Works for 2D or 3D.
    """
    mask = mask.astype(bool)
    if mask.ndim not in (2, 3):
        raise ValueError(f"mask must be 2D or 3D, got {mask.ndim}D")

    # binary erosion (connectivity-1 structure)
    structure = np.ones((3,) * mask.ndim, dtype=bool)
    er = binary_erosion(mask, structure=structure, border_value=0)
    surf = mask & (~er)
    return surf

def _directed_surface_distances(surf_a: np.ndarray, mask_b: np.ndarray, spacing=None) -> np.ndarray:
    """
    For each surface voxel in A, compute distance to nearest voxel of B (actually to B's surface/fg).
    Uses distance transform of ~B (distance to B).
    Returns array of distances at A-surface locations.
    """
    mask_b = mask_b.astype(bool)
    # distance_transform_edt computes distance to nearest zero; so use ~mask_b
    dt = distance_transform_edt(~mask_b, sampling=spacing)
    return dt[surf_a]

def hausdorff_distance(mask_pred: np.ndarray, mask_true: np.ndarray, spacing=None) -> float:
    """
    95th-percentile Hausdorff distance (HD95), symmetric.
    """
    if mask_pred.shape != mask_true.shape:
        raise ValueError("mask_pred and mask_true must have same shape")

    pred = mask_pred.astype(bool)
    true = mask_true.astype(bool)

    pred_any = pred.any()
    true_any = true.any()
    if not pred_any and not true_any:
        return 0.0
    if pred_any != true_any:
        return 40#float("inf")

    surf_p = _surface(pred)
    surf_t = _surface(true)

    if not surf_p.any():
        surf_p = pred
    if not surf_t.any():
        surf_t = true

    d_pt = _directed_surface_distances(surf_p, true, spacing=spacing)
    d_tp = _directed_surface_distances(surf_t, pred, spacing=spacing)

    # HD95 = max(95th percentile of each directed distance set)
    return float(max(np.percentile(d_pt, 95), np.percentile(d_tp, 95)))

def hd95_function(mask_pred, mask_true, spacing=(0.5, 0.5, 1.0)):
    hd95_list = []
    mask_pred = mask_pred.squeeze(1).detach().cpu().numpy()
    mask_pred[mask_pred > 0.5] = 1
    mask_pred[mask_pred <=0.5] = 0
    mask_true = mask_true.squeeze(1).detach().cpu().numpy()


    for i in range(mask_pred.shape[0]):
        hd95 = hausdorff_distance(mask_pred[i], mask_true[i], spacing=spacing)
        hd95_list.append(hd95)
    return torch.tensor(hd95_list)


class SoftDiceBCELoss(nn.Module):
    """
    Dice + BCE with soft labels.
    preds: (B,1,...), in (0,1)
    targets: (B,1,...), in [0,1]
    """

    def __init__(self, lambda_bce=0.5, smooth=1e-6, logits=False):
        super().__init__()
        self.lambda_bce = lambda_bce
        self.smooth = smooth
        self.logits = logits
        self.bce = nn.BCEWithLogitsLoss() if logits else nn.BCELoss()

    def forward(self, preds, targets):
        # preds, targets: (B,1, *spatial)
        assert preds.shape == targets.shape, "Mismatch shapes for preds/targets."

        B = preds.shape[0]
        # flatten spatial dims
        if self.logits:
            preds = torch.sigmoid(preds)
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
            return dice_loss + self.lambda_bce * bce_loss
        else:
            return dice_loss 


def set_seed(seed: int = 42, deterministic: bool = True):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            pass
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def seed_worker(worker_id: int):
    # make dataloader workers deterministic
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
