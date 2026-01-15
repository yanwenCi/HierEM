"""
Validation code for Hierarchical-EM segmentation
(site-aware evaluation + calibration + risk-coverage + voxel-wise AUC).

DataLoader batch format (dict):
    batch = {
      "image":   FloatTensor [B, C, H, W] or [B, C, D, H, W],
      "mask":    FloatTensor [B, 1, H, W] or [B, 1, D, H, W],  # observed label (proxy GT)
      "case_id": LongTensor  [B],
      "site_id": LongTensor  [B],
    }

Outputs:
- Dice, IoU, sensitivity, specificity (global + per-site)
- HD95 (global + per-site)
- Brier score (global + per-site)
- ECE (voxel-wise, sampled)
- Voxel-wise ROC-AUC:
    (A) global sampled AUC over voxels
    (B) case-wise AUC (compute AUC per case, then average)  <-- recommended summary
    (C) per-site case-wise AUC
- Risk–coverage curve (Dice on retained voxels) using uncertainty
- Per-case uncertainty–error correlation (Pearson)

Notes:
- Voxel-wise AUC is sensitive to class imbalance (lots of background).
- Per-case AUC is undefined for cases with only one class in the mask (all 0 or all 1);
  we skip those and report how many were skipped.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import math
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import csv
import json
from sklearn.metrics import roc_auc_score

from utils import hd95_function


# -------------------------
# Basic helpers
# -------------------------

def sigmoid(x: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(x)

def _to_numpy_1d(t: torch.Tensor) -> np.ndarray:
    return t.detach().reshape(-1).cpu().numpy()

def _nanmean_std(x: List[float]) -> Tuple[float, float, int]:
    arr = np.asarray(x, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return float("nan"), 0.0, 0
    if arr.size == 1:
        return float(arr.mean()), 0.0, 1
    return float(arr.mean()), float(arr.std(ddof=1)), int(arr.size)


# -------------------------
# Metrics
# -------------------------

def dice_from_probs(p: torch.Tensor, y: torch.Tensor, thr: float = 0.5, eps: float = 1e-6) -> torch.Tensor:
    """
    p,y: [B,1,...] float
    returns: [B] dice
    """
    pbin = (p >= thr).float()
    ybin = (y > 0.5).float()
    inter = (pbin * ybin).flatten(1).sum(dim=1)
    den = pbin.flatten(1).sum(dim=1) + ybin.flatten(1).sum(dim=1)
    return (2.0 * inter + eps) / (den + eps)

def iou_from_probs(p: torch.Tensor, y: torch.Tensor, thr: float = 0.5, eps: float = 1e-6) -> torch.Tensor:
    pbin = (p >= thr).float()
    ybin = (y > 0.5).float()
    inter = (pbin * ybin).flatten(1).sum(dim=1)
    union = (pbin + ybin - pbin * ybin).flatten(1).sum(dim=1)
    return (inter + eps) / (union + eps)

def confusion_counts(p: torch.Tensor, y: torch.Tensor, thr: float = 0.5) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    p,y: [B,1,...]
    returns TP, FP, TN, FN as [B] float tensors (voxel counts)
    """
    pbin = (p >= thr).float()
    ybin = (y > 0.5).float()
    TP = (pbin * ybin).flatten(1).sum(dim=1)
    FP = (pbin * (1 - ybin)).flatten(1).sum(dim=1)
    TN = ((1 - pbin) * (1 - ybin)).flatten(1).sum(dim=1)
    FN = ((1 - pbin) * ybin).flatten(1).sum(dim=1)
    return TP, FP, TN, FN

def entropy_uncertainty(p: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Bernoulli entropy: -p log p - (1-p) log(1-p)
    """
    p = p.clamp(eps, 1 - eps)
    return -(p * torch.log(p) + (1 - p) * torch.log(1 - p))

def ece_update(
    conf_sum: torch.Tensor,
    acc_sum: torch.Tensor,
    cnt_sum: torch.Tensor,
    probs_1d: torch.Tensor,
    labels_1d: torch.Tensor,
    n_bins: int = 15
):
    """
    Update ECE bins with 1D arrays.
    Here "acc" is mean(label) in the bin (foreground frequency); this is a common proxy for segmentation ECE.
    """
    probs_1d = probs_1d.detach()
    labels_1d = labels_1d.detach()

    bin_ids = torch.clamp((probs_1d * n_bins).long(), 0, n_bins - 1)
    for b in range(n_bins):
        m = (bin_ids == b)
        if m.any():
            cnt = m.sum().float()
            cnt_sum[b] += cnt
            conf_sum[b] += probs_1d[m].sum()
            acc_sum[b] += labels_1d[m].sum()

def ece_finalize(conf_sum: torch.Tensor, acc_sum: torch.Tensor, cnt_sum: torch.Tensor, eps: float = 1e-6) -> float:
    """
    ECE = sum_b (n_b/N) * |acc_b - conf_b|
    """
    N = cnt_sum.sum().clamp_min(eps)
    ece = 0.0
    for b in range(len(cnt_sum)):
        if cnt_sum[b] > 0:
            conf_b = conf_sum[b] / cnt_sum[b]
            acc_b = acc_sum[b] / cnt_sum[b]
            ece += (cnt_sum[b] / N) * torch.abs(acc_b - conf_b)
    return float(ece.item())

def auc_from_flat_numpy(y_true_1d: np.ndarray, y_prob_1d: np.ndarray) -> float:
    y_true_1d = y_true_1d.astype(np.int64)
    y_prob_1d = y_prob_1d.astype(np.float64)
    if np.unique(y_true_1d).size < 2:
        return float("nan")
    return float(roc_auc_score(y_true_1d, y_prob_1d))

def casewise_voxel_auc(p_spatial: torch.Tensor, y_spatial: torch.Tensor) -> float:
    """
    Compute voxel-wise AUC for ONE case (image/volume) by flattening.
    Returns NaN if y has only one class (AUC undefined).
    p_spatial, y_spatial: [H,W] or [D,H,W]
    """
    p1 = _to_numpy_1d(p_spatial).astype(np.float64)
    y1 = (_to_numpy_1d(y_spatial) > 0.5).astype(np.int64)
    if np.unique(y1).size < 2:
        return float("nan")
    return float(roc_auc_score(y1, p1))


# -------------------------
# Accumulators
# -------------------------

@dataclass
class ScalarAverager:
    total: float = 0.0
    sum_sq: float = 0.0
    n: int = 0

    def update(self, v: float, count: int = 1):
        v = float(v)
        c = int(count)
        self.total += v * c
        self.sum_sq += (v * v) * c
        self.n += c

    def mean(self) -> float:
        return self.total / max(self.n, 1)

    def std(self, ddof: int = 1) -> float:
        if self.n <= ddof:
            return 0.0
        mean = self.mean()
        var = (self.sum_sq - self.n * mean * mean) / (self.n - ddof)
        return math.sqrt(max(var, 0.0))

@dataclass
class CountAverager:
    tp: float = 0.0
    fp: float = 0.0
    tn: float = 0.0
    fn: float = 0.0

    def update(self, TP, FP, TN, FN):
        self.tp += float(TP)
        self.fp += float(FP)
        self.tn += float(TN)
        self.fn += float(FN)

    def sensitivity(self, eps: float = 1e-6) -> float:
        return self.tp / (self.tp + self.fn + eps)

    def specificity(self, eps: float = 1e-6) -> float:
        return self.tn / (self.tn + self.fp + eps)

    def precision(self, eps: float = 1e-6) -> float:
        return self.tp / (self.tp + self.fp + eps)


# -------------------------
# Dilation (2D/3D safe)
# -------------------------

@torch.no_grad()
def binary_dilation(mask_spatial: torch.Tensor, iterations: int = 1) -> torch.Tensor:
    """
    mask_spatial: [H,W] or [D,H,W] boolean/0-1
    returns: same shape boolean tensor
    """
    m = mask_spatial.float()
    if m.dim() == 2:
        x = m[None, None]  # [1,1,H,W]
        for _ in range(iterations):
            x = F.max_pool2d(x, kernel_size=3, stride=1, padding=1)
        return (x[0, 0] > 0.5)
    elif m.dim() == 3:
        x = m[None, None]  # [1,1,D,H,W]
        for _ in range(iterations):
            x = F.max_pool3d(x, kernel_size=3, stride=1, padding=1)
        return (x[0, 0] > 0.5)
    else:
        raise ValueError(f"binary_dilation expects 2D or 3D mask, got {tuple(mask_spatial.shape)}")


# -------------------------
# Main validation
# -------------------------

@torch.no_grad()
def validate_hier_em(
    net: torch.nn.Module,
    loader,
    device: torch.device,
    thr: float = 0.5,
    ece_bins: int = 15,
    max_ece_voxels: int = 200_000,

    # # AUC modes:
    # # (A) sampled-global voxel AUC budget
    # max_auc_voxels_global: int = 2_000_000,
    # # (B) sampled-per-site voxel AUC budget
    # max_auc_voxels_per_site: int = 800_000,

    risk_coverages: Optional[List[float]] = None,
    uncertainty_mode: str = "entropy",   # "entropy" | "margin"
    early_stop: bool = False,
    save_logs: Optional[str] = None,
) -> Dict:
    net.eval()

    if risk_coverages is None:
        risk_coverages = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]

    # global aggregators
    dice_avg = ScalarAverager()
    iou_avg = ScalarAverager()
    brier_avg = ScalarAverager()
    hd95_avg = ScalarAverager()
    counts = CountAverager()

    # ECE bins
    conf_sum = torch.zeros(ece_bins, device=device)
    acc_sum = torch.zeros(ece_bins, device=device)
    cnt_sum = torch.zeros(ece_bins, device=device)
    ece_vox_used = 0

    # # sampled-global AUC accumulators
    # auc_vox_used_global = 0
    # auc_p_global: List[np.ndarray] = []
    # auc_y_global: List[np.ndarray] = []

    # # sampled-per-site AUC accumulators
    # site_auc_vox_used: Dict[int, int] = {}
    # site_auc_p: Dict[int, List[np.ndarray]] = {}
    # site_auc_y: Dict[int, List[np.ndarray]] = {}

    # per-site aggregators
    site_dice: Dict[int, ScalarAverager] = {}
    site_iou: Dict[int, ScalarAverager] = {}
    site_counts: Dict[int, CountAverager] = {}
    site_brier: Dict[int, ScalarAverager] = {}
    site_hd95: Dict[int, ScalarAverager] = {}

    # case-wise AUC (recommended): compute per case then average
    case_auc_all: List[float] = []
    site_case_auc: Dict[int, List[float]] = {}

    # per-case uncertainty-error correlation
    case_errors: List[float] = []
    case_uncert: List[float] = []

    # optional per-case log rows
    per_case_rows: List[Dict] = []

    # risk-coverage accumulators
    rc_inter = {c: 0.0 for c in risk_coverages}
    rc_den   = {c: 0.0 for c in risk_coverages}

    for it, batch in enumerate(loader):
        if early_stop and it > 40:
            break

        x = batch["image"].to(device)
        y = batch["mask"].to(device).float()
        site_id = batch["site_id"].to(device).long()
        case_id = batch["case_id"].to(device).long()

        logits = net(x)
        p = sigmoid(logits)              # [B,1,...]
        ybin = (y > 0.5).float()         # [B,1,...]

        # --- metrics per case
        dice_b = dice_from_probs(p, ybin, thr=thr)     # [B]
        iou_b  = iou_from_probs(p, ybin, thr=thr)      # [B]
        TP, FP, TN, FN = confusion_counts(p, ybin, thr=thr)  # [B] voxel counts

        # global update (macro over cases, micro for counts)
        dice_avg.update(float(dice_b.mean().item()), count=int(x.size(0)))
        iou_avg.update(float(iou_b.mean().item()), count=int(x.size(0)))
        counts.update(TP.sum().item(), FP.sum().item(), TN.sum().item(), FN.sum().item())

        # brier per case
        brier_b = (p - ybin).pow(2).mean(dim=list(range(1, p.dim())))  # [B]
        brier_avg.update(float(brier_b.mean().item()), count=int(x.size(0)))

        # hd95 per case (best effort)
        hd95_val = hd95_function(p, ybin, spacing=(0.5, 0.50, 1))
        if isinstance(hd95_val, np.ndarray):
            hd95_val = torch.from_numpy(hd95_val)
        if not torch.is_tensor(hd95_val):
            hd95_val = torch.tensor(hd95_val)
        hd95_val = hd95_val.to(device).float().view(-1)
        if hd95_val.numel() == x.size(0):
            hd95_avg.update(float(hd95_val.mean().item()), count=int(x.size(0)))
        else:
            # fallback: treat as scalar
            hd95_avg.update(float(hd95_val.mean().item()), count=int(x.size(0)))

        # # --- sampled global voxel AUC
        # if auc_vox_used_global < max_auc_voxels_global:
        #     p1 = p.detach().flatten()
        #     y1 = ybin.detach().flatten()
        #     remaining = max_auc_voxels_global - auc_vox_used_global
        #     if p1.numel() > remaining:
        #         idx = torch.randint(0, p1.numel(), size=(remaining,), device=device)
        #         p1 = p1[idx]
        #         y1 = y1[idx]
        #     auc_p_global.append(p1.cpu().numpy().astype(np.float64))
        #     auc_y_global.append(y1.cpu().numpy().astype(np.int64))
        #     auc_vox_used_global += int(p1.numel())

        # --- per-site sampled voxel AUC
        # for sid in site_id.unique().tolist():
        #     sid_int = int(sid)
        #     m = (site_id == sid)

        #     if sid_int not in site_auc_vox_used:
        #         site_auc_vox_used[sid_int] = 0
        #         site_auc_p[sid_int] = []
        #         site_auc_y[sid_int] = []

        #     if site_auc_vox_used[sid_int] < max_auc_voxels_per_site:
        #         ps = p[m].detach().flatten()
        #         ys = ybin[m].detach().flatten()
        #         remaining_s = max_auc_voxels_per_site - site_auc_vox_used[sid_int]
        #         if ps.numel() > remaining_s:
        #             idxs = torch.randint(0, ps.numel(), size=(remaining_s,), device=device)
        #             ps = ps[idxs]
        #             ys = ys[idxs]
        #         site_auc_p[sid_int].append(ps.cpu().numpy().astype(np.float64))
        #         site_auc_y[sid_int].append(ys.cpu().numpy().astype(np.int64))
        #         site_auc_vox_used[sid_int] += int(ps.numel())

        # --- ECE sampling
        if ece_vox_used < max_ece_voxels:
            p1 = p.detach().flatten()
            y1 = ybin.detach().flatten()
            remaining = max_ece_voxels - ece_vox_used
            if p1.numel() > remaining:
                idx = torch.randint(0, p1.numel(), size=(remaining,), device=device)
                p1 = p1[idx]
                y1 = y1[idx]
            ece_update(conf_sum, acc_sum, cnt_sum, p1, y1, n_bins=ece_bins)
            ece_vox_used += int(p1.numel())

        # --- uncertainty per case & error per case
        if uncertainty_mode == "entropy":
            u = entropy_uncertainty(p)  # [B,1,...]
        elif uncertainty_mode == "margin":
            u = (p - 0.5).abs() * (-1.0)  # higher => more uncertain
        else:
            raise ValueError(f"unknown uncertainty_mode={uncertainty_mode}")

        u_case = u.flatten(1).mean(dim=1)  # [B]
        err_case = 1.0 - dice_b            # [B]
        case_uncert.extend(u_case.detach().cpu().numpy().tolist())
        case_errors.extend(err_case.detach().cpu().numpy().tolist())

        # --- case-wise AUC (per image/volume, then averaged)
        B = int(x.size(0))
        for b in range(B):
            sid = int(site_id[b].item())
            auc_case = casewise_voxel_auc(p[b, 0], ybin[b, 0])  # NaN if undefined
            case_auc_all.append(auc_case)
            site_case_auc.setdefault(sid, []).append(auc_case)

            # optional per-case log
            if save_logs is not None:
                per_case_rows.append({
                    "site_id": sid,
                    "case_id": int(case_id[b].detach().cpu().item()),
                    "dice":  float(dice_b[b].detach().cpu().item()),
                    "iou":   float(iou_b[b].detach().cpu().item()),
                    "brier": float(brier_b[b].detach().cpu().item()),
                    "hd95":  float(hd95_val[b].detach().cpu().item()) if b < hd95_val.numel() else float("nan"),
                    "TP": float(TP[b].detach().cpu().item()),
                    "FP": float(FP[b].detach().cpu().item()),
                    "TN": float(TN[b].detach().cpu().item()),
                    "FN": float(FN[b].detach().cpu().item()),
                    "auc_casewise": float(auc_case),
                })

        # --- per-site metric aggregators
        for sid in site_id.unique().tolist():
            sid_int = int(sid)
            m = (site_id == sid)

            if sid_int not in site_dice:
                site_dice[sid_int] = ScalarAverager()
                site_iou[sid_int] = ScalarAverager()
                site_counts[sid_int] = CountAverager()
                site_brier[sid_int] = ScalarAverager()
                site_hd95[sid_int] = ScalarAverager()

            site_dice[sid_int].update(float(dice_b[m].mean().item()), count=int(m.sum().item()))
            site_iou[sid_int].update(float(iou_b[m].mean().item()), count=int(m.sum().item()))
            site_brier[sid_int].update(float(brier_b[m].mean().item()), count=int(m.sum().item()))
            site_counts[sid_int].update(TP[m].sum().item(), FP[m].sum().item(), TN[m].sum().item(), FN[m].sum().item())

            # hd95 per site (best effort)
            if hd95_val.numel() == B:
                site_hd95[sid_int].update(float(hd95_val[m].mean().item()), count=int(m.sum().item()))
            else:
                site_hd95[sid_int].update(float(hd95_val.mean().item()), count=int(m.sum().item()))

        # --- risk-coverage (voxel-wise abstention by uncertainty) on ROI around predicted positives
        for b in range(B):
            pb = p[b, 0]
            yb = ybin[b, 0]
            ub = u[b, 0]

            pred_pos = (pb >= 0.01)
            roi = binary_dilation(pred_pos, iterations=1)
            if roi.sum().item() < 1:
                roi = torch.ones_like(roi, dtype=torch.bool)

            uu = ub[roi].flatten()
            pp = pb[roi].flatten()
            yy = yb[roi].flatten()

            V = int(uu.numel())
            if V < 1:
                continue

            order = torch.argsort(uu)  # low uncertainty first
            for cov in risk_coverages:
                keep = int(max(1, round(cov * V)))
                idx_keep = order[:keep]
                pp_k = pp[idx_keep]
                yy_k = yy[idx_keep]
                pred_k = (pp_k >= thr).float()
                inter = (pred_k * yy_k).sum().item()
                den = (pred_k.sum().item() + yy_k.sum().item())
                rc_inter[cov] += 2.0 * inter
                rc_den[cov] += den

    # -------------------------
    # Finalize
    # -------------------------

    ece = ece_finalize(conf_sum, acc_sum, cnt_sum)

    # uncertainty-error Pearson correlation
    if len(case_errors) >= 2 and np.std(case_errors) > 0 and np.std(case_uncert) > 0:
        corr = float(np.corrcoef(np.array(case_uncert), np.array(case_errors))[0, 1])
    else:
        corr = float("nan")

    # risk-coverage dice
    rc_dice = [float((rc_inter[c] + 1e-6) / (rc_den[c] + 1e-6)) for c in risk_coverages]

    # # sampled global voxel AUC
    # if len(auc_y_global) > 0:
    #     y_all = np.concatenate(auc_y_global, axis=0)
    #     p_all = np.concatenate(auc_p_global, axis=0)
    #     auc_voxel_sampled_global = auc_from_flat_numpy(y_all, p_all)
    # else:
    #     auc_voxel_sampled_global = float("nan")

    # # sampled per-site voxel AUC
    # site_auc_voxel_sampled: Dict[int, float] = {}
    # for sid_int in site_auc_y.keys():
    #     if len(site_auc_y[sid_int]) == 0:
    #         site_auc_voxel_sampled[sid_int] = float("nan")
    #         continue
    #     ys = np.concatenate(site_auc_y[sid_int], axis=0)
    #     ps = np.concatenate(site_auc_p[sid_int], axis=0)
    #     site_auc_voxel_sampled[sid_int] = auc_from_flat_numpy(ys, ps)

    # case-wise AUC (recommended summary)
    auc_case_mean, auc_case_std, auc_case_n = _nanmean_std(case_auc_all)
    auc_case_skipped = int(len(case_auc_all) - auc_case_n)

    # per-site case-wise AUC
    site_auc_casewise: Dict[int, Dict[str, float]] = {}
    for sid_int, auc_list in site_case_auc.items():
        m, s, n = _nanmean_std(auc_list)
        site_auc_casewise[int(sid_int)] = {
            "auc_casewise_mean": m,
            "auc_casewise_std": s,
            "n_valid_cases": int(n),
            "n_skipped_cases": int(len(auc_list) - n),
        }

    # per-site metrics dict
    per_site = {}
    for sid_int in sorted(site_dice.keys()):
        per_site[int(sid_int)] = {
            "dice_mean": site_dice[sid_int].mean(),
            "iou_mean": site_iou[sid_int].mean(),
            "prec": site_counts[sid_int].precision(),
            "sens": site_counts[sid_int].sensitivity(),
            "spec": site_counts[sid_int].specificity(),
            "brier": site_brier[sid_int].mean(),
            "hd95": site_hd95[sid_int].mean(),

            # AUC summaries:
            # "auc_voxel_sampled": site_auc_voxel_sampled.get(int(sid_int), float("nan")),
            # "auc_voxels_used": int(site_auc_vox_used.get(int(sid_int), 0)),
            "auc_casewise_mean": site_auc_casewise.get(int(sid_int), {}).get("auc_casewise_mean", float("nan")),
            "auc_casewise_std": site_auc_casewise.get(int(sid_int), {}).get("auc_casewise_std", 0.0),
            "auc_casewise_n_valid": site_auc_casewise.get(int(sid_int), {}).get("n_valid_cases", 0),
            "auc_casewise_n_skipped": site_auc_casewise.get(int(sid_int), {}).get("n_skipped_cases", 0),
        }

    # plot risk-coverage
    try:
        plt.figure()
        plt.plot(risk_coverages, rc_dice, marker="o")
        plt.grid(True)
        plt.xlabel("Coverage (fraction retained)")
        plt.ylabel("Dice on retained voxels")
        plt.title("Risk–Coverage Curve")
        plt.savefig("risk_coverage_dice.png", bbox_inches="tight")
        plt.close()
    except Exception as e:
        print(f"[WARN] Could not save risk_coverage_dice.png: {e}")

    out = {
        "thr": thr,
        "dice_mean": dice_avg.mean(),
        "dice_std": dice_avg.std(),
        "iou_mean": iou_avg.mean(),
        "iou_std": iou_avg.std(),
        "prec": counts.precision(),
        "sens": counts.sensitivity(),
        "spec": counts.specificity(),
        "brier": brier_avg.mean(),
        "brier_std": brier_avg.std(),
        "hd95": hd95_avg.mean(),
        "hd95_std": hd95_avg.std(),
        "ece": ece,
        "ece_voxels_used": int(ece_vox_used),

        # AUC outputs
        # "auc_voxel_sampled_global": auc_voxel_sampled_global,
        # "auc_voxels_used_global": int(auc_vox_used_global),
        "auc_casewise_mean": auc_case_mean,
        "auc_casewise_std": auc_case_std,
        "auc_casewise_n_valid": int(auc_case_n),
        "auc_casewise_n_skipped": int(auc_case_skipped),

        "uncertainty_error_corr": corr,
        "risk_coverage": {
            "coverages": risk_coverages,
            "dice": rc_dice,
            "uncertainty_mode": uncertainty_mode,
        },
        "per_site": per_site,
    }

    if save_logs is not None:
        # mean results
        with open(f"checkpoints/{save_logs}_mean_results.json", "w") as f:
            json.dump(out, f, indent=2)

        # per-case results
        with open(f"checkpoints/{save_logs}_per_case_results.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "site_id", "case_id", "dice", "iou", "hd95", "brier",
                "TP", "FP", "TN", "FN", "auc_casewise"
            ])
            for row in per_case_rows:
                writer.writerow([
                    row["site_id"], row["case_id"], row["dice"], row["iou"], row["hd95"], row["brier"],
                    row["TP"], row["FP"], row["TN"], row["FN"], row["auc_casewise"]
                ])

    return out


# -------------------------
# Pretty print helper
# -------------------------

def print_validation_report(res: Dict):
    print(f"Threshold: {res['thr']}")
    print(f"Dice(mean): {res['dice_mean']:.4f}   IoU(mean): {res['iou_mean']:.4f}  HD95(mean): {res['hd95']:.4f}")
    print(f"Dice(std):  {res['dice_std']:.4f}   IoU(std):  {res['iou_std']:.4f}  HD95(std):  {res['hd95_std']:.4f}")
    print(f"Sens: {res['sens']:.4f}   Spec: {res['spec']:.4f}  Prec: {res['prec']:.4f}")
    print(f"Brier: {res['brier']:.6f}  ECE: {res['ece']:.6f}  Unc-Err Corr: {res['uncertainty_error_corr']:.4f}")

    # print(f"\nAUC (voxel-wise, sampled global): {res['auc_voxel_sampled_global']:.6f}  "
    #       f"(voxels used: {res['auc_voxels_used_global']})")
    print(f"AUC (voxel-wise, case-wise mean±std): {res['auc_casewise_mean']:.6f} ± {res['auc_casewise_std']:.6f}  "
          f"(valid cases: {res['auc_casewise_n_valid']}, skipped: {res['auc_casewise_n_skipped']})")

    print("\nRisk–Coverage (Dice on retained voxels):")
    for c, d in zip(res["risk_coverage"]["coverages"], res["risk_coverage"]["dice"]):
        print(f"  coverage={c:>4.2f}  dice={d:.4f}")

    print("\nPer-site:")
    for sid, r in res["per_site"].items():
        print(
            f"  site={sid}: dice={r['dice_mean']:.4f}, iou={r['iou_mean']:.4f}, "
            f"sens={r['sens']:.4f}, spec={r['spec']:.4f}, brier={r['brier']:.6f}, hd95={r['hd95']:.4f}, "
            # f"auc_voxel_sampled={r['auc_voxel_sampled']:.6f} (vox={r['auc_voxels_used']}), "
            f"auc_casewise={r['auc_casewise_mean']:.6f}±{r['auc_casewise_std']:.6f} "
            f"(valid={r['auc_casewise_n_valid']}, skipped={r['auc_casewise_n_skipped']})"
        )


# -------------------------
# Example usage
# -------------------------
"""
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
res = validate_hier_em(
    net, val_loader, device=device,
    thr=0.5,
    uncertainty_mode="entropy",
    save_logs="val_run"
)
print_validation_report(res)
"""
