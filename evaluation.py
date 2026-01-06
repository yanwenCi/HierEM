"""
Validation code for Hierarchical-EM segmentation (site-aware evaluation + calibration + risk-coverage).

Assumes your DataLoader yields dict batches like:
    batch = {
      "image":   FloatTensor [B, C, H, W, (D)],
      "mask":    FloatTensor [B, 1, H, W, (D)]  # observed (noisy) label
      "case_id": LongTensor  [B],
      "site_id": LongTensor  [B],
    }

This evaluates against the observed mask Y (proxy ground-truth), and provides:
- Dice, IoU, sensitivity, specificity (global + per-site)
- Brier score (calibration proxy)
- ECE (Expected Calibration Error) (pixel-wise, sampled)
- Risk–coverage curve using uncertainty (entropy or |p-0.5|)
- Per-case uncertainty–error correlation

If you have a multi-reader subset, see the end ("Optional: multi-reader evaluation").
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
from utils import hd95_function
import json
# -------------------------
# Metric helpers
# -------------------------

def sigmoid(x: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(x)


def dice_from_probs(p: torch.Tensor, y: torch.Tensor, thr: float = 0.5, eps: float = 1e-6) -> torch.Tensor:
    """
    p,y: [B,1,...] float
    returns [B] dice
    """
    pbin = (p >= thr).float()
    y = (y > 0.5).float()
    inter = (pbin * y).flatten(1).sum(dim=1)
    den = pbin.flatten(1).sum(dim=1) + y.flatten(1).sum(dim=1)
    return (2.0 * inter + eps) / (den + eps)

def iou_from_probs(p: torch.Tensor, y: torch.Tensor, thr: float = 0.5, eps: float = 1e-6) -> torch.Tensor:
    pbin = (p >= thr).float()
    y = (y > 0.5).float()
    inter = (pbin * y).flatten(1).sum(dim=1)
    union = (pbin + y - pbin * y).flatten(1).sum(dim=1)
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
    Pixel-wise Bernoulli entropy: -p log p - (1-p) log(1-p)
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
    Update ECE bins with 1D arrays of probabilities and labels.
    """
    probs_1d = probs_1d.detach()
    labels_1d = labels_1d.detach()

    bin_ids = torch.clamp((probs_1d * n_bins).long(), 0, n_bins - 1)
    # per-bin sums
    for b in range(n_bins):
        m = (bin_ids == b)
        if m.any():
            cnt = m.sum().float()
            cnt_sum[b] += cnt
            conf_sum[b] += probs_1d[m].sum()
            acc_sum[b] += labels_1d[m].sum()  # "accuracy" for segmentation is just mean label within bin

def ece_finalize(conf_sum: torch.Tensor, acc_sum: torch.Tensor, cnt_sum: torch.Tensor, eps: float = 1e-6) -> float:
    """
    ECE = sum_b (n_b/N) * |acc_b - conf_b|
    where acc_b = mean(label), conf_b = mean(prob) within the bin.
    """
    N = cnt_sum.sum().clamp_min(eps)
    ece = 0.0
    for b in range(len(cnt_sum)):
        if cnt_sum[b] > 0:
            conf_b = conf_sum[b] / cnt_sum[b]
            acc_b = acc_sum[b] / cnt_sum[b]
            ece += (cnt_sum[b] / N) * torch.abs(acc_b - conf_b)
    return float(ece.item())


# -------------------------
# Accumulators
# -------------------------

@dataclass
class ScalarAverager:
    def __init__(self):
        self.total = 0.0
        self.sum_sq = 0.0
        self.n = 0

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
        var = (self.sum_sq - self.n * mean * mean) / (self.n - ddof)  # ddof=1 => sample std
        return math.sqrt(max(var, 0.0))

@dataclass
class CountAverager:
    # for voxel counts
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

@dataclass
class RiskCoverageResult:
    coverages: List[float]
    dice: List[float]


# -------------------------
# Main validation
# -------------------------

@torch.no_grad()
def binary_dilation_torch(mask: torch.Tensor, iterations: int = 1) -> torch.Tensor:
    """
    mask: [D,H,W] boolean or 0/1 tensor
    returns: [D,H,W] boolean tensor
    """
    x = mask.float()[None, None]  # [1,1,D,H,W]
    for _ in range(iterations):
        x = F.max_pool3d(x, kernel_size=3, stride=1, padding=1)
    return (x[0, 0] > 0.5)

@torch.no_grad()
def validate_hier_em(
    net: torch.nn.Module,
    loader,
    device: torch.device,
    thr: float = 0.5,
    ece_bins: int = 15,
    max_ece_voxels: int = 200_000,
    risk_coverages: Optional[List[float]] = None,
    uncertainty_mode: str = "entropy",  # "entropy" | "margin"
    early_stop: bool = False,
    save_logs: str = None,
) -> Dict:
    """
    Returns a dict containing:
      - global metrics: dice_mean, iou_mean, sens, spec, brier, ece
      - per-site metrics
      - uncertainty_error_corr (Pearson over cases)
      - risk_coverage curve (dice vs retained voxel coverage)
    """
    net.eval()

    if risk_coverages is None:
        risk_coverages = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]

    # global aggregators
    dice_avg = ScalarAverager()
    iou_avg = ScalarAverager()
    brier_avg = ScalarAverager()
    counts = CountAverager()
    hd95_avg = ScalarAverager()

    # ECE bins
    conf_sum = torch.zeros(ece_bins, device=device)
    acc_sum = torch.zeros(ece_bins, device=device)
    cnt_sum = torch.zeros(ece_bins, device=device)
    ece_vox_used = 0

    # per-site aggregators
    site_dice: Dict[int, ScalarAverager] = {}
    site_iou: Dict[int, ScalarAverager] = {}
    site_counts: Dict[int, CountAverager] = {}
    site_brier: Dict[int, ScalarAverager] = {}
    site_hd95: Dict[int, ScalarAverager] = {}
    # per-case error/uncertainty for correlation
    case_errors = []
    case_uncert = []
    per_case_rows =[]
    # risk-coverage accumulators (sum numerator/denom for dice on retained voxels)
    rc_inter = {c: 0.0 for c in risk_coverages}
    rc_den   = {c: 0.0 for c in risk_coverages}

    for i, batch in enumerate(loader):
        if early_stop and i > 40:
            break
        
        x = batch["image"].to(device)
        y = batch["mask"].to(device).float()
        site_id = batch["site_id"].to(device).long()
        case_id = batch["case_id"].to(device).long()
        if x.size(0)*(i+1) > 400:
            break
        logits = net(x)
        p = sigmoid(logits)  # [B,1,...]
        ybin = (y > 0.5).float()

        # --- core segmentation metrics (per-case, averaged)
        dice_b = dice_from_probs(p, ybin, thr=thr)  # [B]
        iou_b  = iou_from_probs(p, ybin, thr=thr)   # [B]

        dice_avg.update(float(dice_b.mean().item()), count=x.size(0))
        iou_avg.update(float(iou_b.mean().item()), count=x.size(0))

        # voxel confusion totals for sens/spec
        TP, FP, TN, FN = confusion_counts(p, ybin, thr=thr)
        counts.update(TP.sum().item(), FP.sum().item(), TN.sum().item(), FN.sum().item())

        # brier score (pixel-wise MSE)
        brier = (p - ybin).pow(2).mean(dim=list(range(1, p.dim())))  # [B]
        brier_avg.update(float(brier.mean().item()), count=x.size(0))

        # hd95
        hd95 = hd95_function(p, ybin, spacing=(0.5, 0.50, 1))
        hd95_avg.update(float(hd95.mean().item()), count=x.size(0))


        # --- per-case breakdown
        B = int(site_id.shape[0])

        for i in range(B):
            sid = int(site_id[i].item()) if torch.is_tensor(site_id[i]) else int(site_id[i])
            if save_logs is not None:
                per_case_rows.append({
                "site_id": sid,
                "case_id": (case_id[i].detach().cpu().item() if case_id is not None else None),

                "dice":  float(dice_b[i].detach().cpu().item()),
                "iou":   float(iou_b[i].detach().cpu().item()),
                "brier": float(brier[i].detach().cpu().item()),
                "hd95":  float(hd95[i].detach().item()),

                "TP": float(TP[i].detach().cpu().item()),
                "FP": float(FP[i].detach().cpu().item()),
                "TN": float(TN[i].detach().cpu().item()),
                "FN": float(FN[i].detach().cpu().item()),
                })

        # --- per-site breakdown
        for sid in site_id.unique().tolist():
            m = (site_id == sid)
            if sid not in site_dice:
                site_dice[sid] = ScalarAverager()
                site_iou[sid] = ScalarAverager()
                site_counts[sid] = CountAverager()
                site_brier[sid] = ScalarAverager()
                site_hd95[sid] = ScalarAverager()

            site_dice[sid].update(float(dice_b[m].mean().item()), count=int(m.sum().item()))
            site_iou[sid].update(float(iou_b[m].mean().item()), count=int(m.sum().item()))
            site_brier[sid].update(float(brier[m].mean().item()), count=int(m.sum().item()))
            site_counts[sid].update(
                TP[m].sum().item(), FP[m].sum().item(), TN[m].sum().item(), FN[m].sum().item()
            )
            site_hd95[sid].update(float(hd95[m.cpu()].mean().item()), count=int(m.sum().item()))
        # --- ECE (sample voxels for memory)
        if ece_vox_used < max_ece_voxels:
            # flatten all voxels in batch
            p1 = p.flatten()
            y1 = ybin.flatten()
            remaining = max_ece_voxels - ece_vox_used
            if p1.numel() > remaining:
                # random subsample
                idx = torch.randint(0, p1.numel(), size=(remaining,), device=device)
                p1 = p1[idx]
                y1 = y1[idx]
            ece_update(conf_sum, acc_sum, cnt_sum, p1, y1, n_bins=ece_bins)
            ece_vox_used += int(p1.numel())

        # --- uncertainty per-case + error per-case
        if uncertainty_mode == "entropy":
            u = entropy_uncertainty(p)  # [B,1,...]
        elif uncertainty_mode == "margin":
            u = (p - 0.5).abs() * (-1.0)  # higher = more uncertain -> negative margin
        else:
            raise ValueError(f"unknown uncertainty_mode={uncertainty_mode}")

        u_case = u.flatten(1).mean(dim=1)      # [B]
        err_case = 1.0 - dice_b                # [B]
        case_uncert.extend(u_case.detach().cpu().numpy().tolist())
        case_errors.extend(err_case.detach().cpu().numpy().tolist())

        # --- risk-coverage (voxel-wise abstention by uncertainty)
        # Define uncertainty scalar per voxel and keep the most confident fraction.
        # Dice computed only on retained voxels (masked Dice).
        u_flat = u.flatten(1)       # [B, V]
        p_flat = p.flatten(1)       # [B, V]
        y_flat = ybin.flatten(1)    # [B, V]

        pred_bin = (p_flat > 0.01) # 0.01 is the threshold for the prediction
        roi = binary_dilation_torch(pred_bin, iterations=1)
        for b in range(x.size(0)):
            roi_bin = roi[b]
            uu = u_flat[b][roi_bin]  # [V]
            pp = p_flat[b][roi_bin]
            yy = y_flat[b][roi_bin]
            V = uu.numel()
            

            # sort by increasing uncertainty (most confident first)
            order = torch.argsort(uu)  # low entropy first
            for cov in risk_coverages:
                keep = int(max(1, round(cov * V)))
                idx_keep = order[:keep]
                keep_mask = torch.zeros_like(order)
                keep_mask[idx_keep] = 1
                
                pp_k = pp[idx_keep]
                yy_k = yy[idx_keep]
                pred_k = (pp_k >= thr).float()
                inter = (pred_k * yy_k).sum().item()
                den = (pred_k.sum().item() + yy_k.sum().item())
                rc_inter[cov] += 2.0 * inter
                rc_den[cov] += den

    # finalize ECE
    ece = ece_finalize(conf_sum, acc_sum, cnt_sum)

    # uncertainty-error correlation (Pearson)
    if len(case_errors) >= 2 and np.std(case_errors) > 0 and np.std(case_uncert) > 0:
        corr = float(np.corrcoef(np.array(case_uncert), np.array(case_errors))[0, 1])
    else:
        corr = float("nan")

    # risk-coverage dice
    rc_dice = []
    for cov in risk_coverages:
        rc_dice.append(float((rc_inter[cov] + 1e-6) / (rc_den[cov] + 1e-6)))

    # per-site results dict
    per_site = {}
    for sid in sorted(site_dice.keys()):
        per_site[int(sid)] = {
            "dice_mean": site_dice[sid].mean(),
            "iou_mean": site_iou[sid].mean(),
            "prec": site_counts[sid].precision(),
            "sens": site_counts[sid].sensitivity(),
            "spec": site_counts[sid].specificity(),
            "brier": site_brier[sid].mean(),
            "hd95": site_hd95[sid].mean(),
        }

    plt.plot(risk_coverages, rc_dice)
    plt.grid()
    plt.savefig("risk_coverage_dice.png")
    plt.close()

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
        "uncertainty_error_corr": corr,
        "risk_coverage": {
            "coverages": risk_coverages,
            "dice": rc_dice,
            "uncertainty_mode": uncertainty_mode,
        },
        "per_site": per_site,
        "ece_voxels_used": int(ece_vox_used),
    }
    if save_logs is not None:
        with open(f'checkpoints/{save_logs}_mean_results.json', 'w') as f:
            json.dump(out, f)

        with open(f'checkpoints/{save_logs}_per_case_results.csv', 'w') as f:
            writer = csv.writer(f)
            writer.writerow(['site_id', 'case_id', 'dice', 'iou', 'hd95', 'brier', 'TP', 'FP', 'TN', 'FN'])
            for row in per_case_rows:
                writer.writerow([row['site_id'], row['case_id'], row['dice'], row['iou'], row['hd95'], row['brier'], row['TP'], row['FP'], row['TN'], row['FN']])
            # write the mean results
            
    return out


    

# -------------------------
# Pretty print helper
# -------------------------

def print_validation_report(res: Dict):
    print(f"Threshold: {res['thr']}")
    print(f"Dice(mean): {res['dice_mean']:.4f}   IoU(mean): {res['iou_mean']:.4f}  HD95(mean): {res['hd95']:.4f}")
    print(f"Dice(std): {res['dice_std']:.4f}   IoU(std): {res['iou_std']:.4f}  HD95(std): {res['hd95_std']:.4f}")
    print(f"Sens: {res['sens']:.4f}   Spec: {res['spec']:.4f}  Prec: {res['prec']:.4f}")
    print(f"Brier: {res['brier']:.6f}  ECE: {res['ece']:.6f}  Unc-Err Corr: {res['uncertainty_error_corr']:.4f}")
    print("Risk–Coverage (Dice on retained voxels):")
    for c, d in zip(res["risk_coverage"]["coverages"], res["risk_coverage"]["dice"]):
        print(f"  coverage={c:>4.2f}  dice={d:.4f}")
    print("Per-site:")
    for sid, r in res["per_site"].items():
        print(f"  site={sid}: dice={r['dice_mean']:.4f}, iou={r['iou_mean']:.4f}, sens={r['sens']:.4f}, spec={r['spec']:.4f}, brier={r['brier']:.6f}, hd95={r['hd95']:.4f}")

def plot_risk_coverage_dice(res: Dict):
    risk_coverages = res["risk_coverage"]["coverages"]
    rc_dice = res["risk_coverage"]["dice"]

    fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=200)

    ax.plot(
    risk_coverages,
    rc_dice,
    marker="o",
    linewidth=2.0,
    markersize=4.5,
    )

    ax.set_title("Risk–Coverage Curve (Dice on Retained Voxels)", pad=10)
    ax.set_xlabel("Coverage (fraction retained)")
    ax.set_ylabel("Dice")

    ax.set_xlim(min(risk_coverages), max(risk_coverages))
    ax.set_ylim(0, 1)  # or: (max(0, min(rc_dice) - 0.05), min(1, max(rc_dice) + 0.05))

    ax.grid(True, which="major", linestyle="--", linewidth=0.8, alpha=0.6)

    # Clean up spines for a modern look
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Optional: annotate best point
    best_i = max(range(len(rc_dice)), key=lambda i: rc_dice[i])
    ax.scatter([risk_coverages[best_i]], [rc_dice[best_i]], zorder=3)
    ax.annotate(
    f"best: {rc_dice[best_i]:.3f} @ {risk_coverages[best_i]:.2f}",
    (risk_coverages[best_i], rc_dice[best_i]),
    textcoords="offset points",
    xytext=(8, 8),
    fontsize=9,
    )

    fig.tight_layout()
    fig.savefig("risk_coverage_dice.png", bbox_inches="tight")
    plt.close(fig)



# -------------------------
# Example usage
# -------------------------
"""
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
res = validate_hier_em(net, val_loader, device=device, thr=0.5, uncertainty_mode="entropy")
print_validation_report(res)
"""
