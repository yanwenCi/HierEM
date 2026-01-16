from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import argparse
from torch.utils.data import DataLoader
import cv2
# self written
from multiset_dataloader import HierEMDataset, make_train_transform_3d, make_val_transform_3d
from utils import get_unet
from evaluation import validate_hier_em, print_validation_report
from utils import dice_loss, dice_ce_loss, get_unet, sigmoid_ramp
from utils import set_seed, seed_worker
# -----------------------------
#  Utilities
# -----------------------------

def _safe_log(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return torch.log(torch.clamp(x, min=eps, max=1 - eps))

def _ensure_1ch(y: torch.Tensor) -> torch.Tensor:
    # y: [B, ...] or [B,1,...] -> [B,1,...]
    if y.dim() >= 2 and y.size(1) != 1:
        # if it's [B, D, H, W] (no channel), add channel
        if y.dim() >= 4:
            return y.unsqueeze(1)
    if y.dim() >= 2 and y.size(1) == 1:
        return y
    return y.unsqueeze(1)

def scatter_add_1d(dest: torch.Tensor, idx: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    """
    dest: [K]
    idx: [B]
    src: [B]
    """
    return dest.scatter_add(0, idx, src)

def reduce_sum_per_sample(t: torch.Tensor) -> torch.Tensor:
    """
    t: [B, 1, ...] -> [B] by summing over spatial dims.
    """
    return t.flatten(1).sum(dim=1)


# -----------------------------
#  Model: segmentation net (placeholder)
# -----------------------------

class SimpleUNet(nn.Module):
    """
    Small UNet-like network for demonstration (2D or 3D depending on input).
    Replace with MONAI UNet / nnU-Net / your architecture.
    """
    def __init__(self, in_ch: int = 1, base: int = 16, is_3d: bool = True):
        super().__init__()
        Conv = nn.Conv3d if is_3d else nn.Conv2d
        Norm = nn.InstanceNorm3d if is_3d else nn.InstanceNorm2d
        Pool = nn.MaxPool3d if is_3d else nn.MaxPool2d
        Up = nn.ConvTranspose3d if is_3d else nn.ConvTranspose2d

        def block(cin, cout):
            return nn.Sequential(
                Conv(cin, cout, 3, padding=1),
                Norm(cout),
                nn.LeakyReLU(0.1, inplace=True),
                Conv(cout, cout, 3, padding=1),
                Norm(cout),
                nn.LeakyReLU(0.1, inplace=True),
            )

        self.enc1 = block(in_ch, base)
        self.pool1 = Pool(2)
        self.enc2 = block(base, base * 2)
        self.pool2 = Pool(2)

        self.bot = block(base * 2, base * 4)

        self.up2 = Up(base * 4, base * 2, kernel_size=2, stride=2)
        self.dec2 = block(base * 4, base * 2)
        self.up1 = Up(base * 2, base, kernel_size=2, stride=2)
        self.dec1 = block(base * 2, base)

        self.out = Conv(base, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        b = self.bot(self.pool2(e2))
        d2 = self.up2(b)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        return self.out(d1)  # logits


# -----------------------------
#  Hierarchical reliability parameters (phi)
# -----------------------------

class HierReliability(nn.Module):
    """
    phi parameters:
        mu_alpha, mu_beta: scalars
        a_s_raw, b_s_raw  : site effects [S], centered to enforce sum=0
        u_k, v_k          : case effects [K]
    """
    def __init__(
        self,
        num_sites: int,
        num_cases: int,
        init_alpha: float = 0.90,
        init_beta: float = 0.90,
        sigma_a: float = 0.5,
        sigma_b: float = 0.5,
        sigma_u: float = 0.5,
        sigma_v: float = 0.5,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.S = int(num_sites)
        self.K = int(num_cases)

        # init logits near desired alpha/beta
        mu_a0 = torch.logit(torch.tensor(init_alpha))
        mu_b0 = torch.logit(torch.tensor(init_beta))

        self.mu_alpha = nn.Parameter(mu_a0.clone())
        self.mu_beta  = nn.Parameter(mu_b0.clone())

        self.a_s_raw = nn.Parameter(torch.zeros(self.S))
        self.b_s_raw = nn.Parameter(torch.zeros(self.S))

        self.u_k = nn.Parameter(torch.zeros(self.K))
        self.v_k = nn.Parameter(torch.zeros(self.K))

        self.sigma_a = float(sigma_a)
        self.sigma_b = float(sigma_b)
        self.sigma_u = float(sigma_u)
        self.sigma_v = float(sigma_v)

        if device is not None:
            self.to(device)

    @property
    def a_s(self) -> torch.Tensor:
        # enforce sum_s a_s = 0
        return self.a_s_raw - self.a_s_raw.mean()

    @property
    def b_s(self) -> torch.Tensor:
        return self.b_s_raw - self.b_s_raw.mean()

    def alpha_beta_for_batch(
        self,
        site_id: torch.LongTensor,
        case_id: torch.LongTensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns per-sample alpha,beta in [0,1], shapes [B].
        """
        a = self.a_s[site_id]  # [B]
        b = self.b_s[site_id]  # [B]
        u = self.u_k[case_id]  # [B]
        v = self.v_k[case_id]  # [B]
        alpha = torch.sigmoid(self.mu_alpha + a + u)
        beta  = torch.sigmoid(self.mu_beta  + b + v)
        return alpha, beta

    def penalty(self) -> torch.Tensor:
        # Gaussian priors -> L2 penalties
        pen = (self.a_s ** 2).sum() / (2 * self.sigma_a ** 2)
        pen = pen + (self.b_s ** 2).sum() / (2 * self.sigma_b ** 2)
        pen = pen + (self.u_k ** 2).sum() / (2 * self.sigma_u ** 2)
        pen = pen + (self.v_k ** 2).sum() / (2 * self.sigma_v ** 2)
        return pen


# -----------------------------
#  E-step: compute q given logits + (alpha,beta) and observed y
# -----------------------------

@torch.no_grad()
def compute_posterior_q_from_logits(
    logits: torch.Tensor,            # [B,1,...]
    y: torch.Tensor,                 # [B,1,...] in {0,1}
    alpha: torch.Tensor,             # [B]
    beta: torch.Tensor,              # [B]
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    q(x) = sigmoid( logit(pi(x)) + Delta(y(x), alpha, beta) )
    Here logit(pi)=logits.
    Delta:
        if y=1: log(alpha/(1-beta))
        if y=0: log((1-alpha)/beta)
    """
    y = _ensure_1ch(y).float()
    # reshape alpha/beta to broadcast over spatial dims
    view_shape = [alpha.shape[0], 1] + [1] * (logits.dim() - 2)
    alpha_b = alpha.view(*view_shape)
    beta_b  = beta.view(*view_shape)

    delta_pos = _safe_log(alpha_b, eps) - _safe_log(1.0 - beta_b, eps)
    delta_neg = _safe_log(1.0 - alpha_b, eps) - _safe_log(beta_b, eps)

    delta = torch.where(y > 0.5, delta_pos, delta_neg)
    q = torch.sigmoid(logits + delta)
    return q


# -----------------------------
#  M-step (phi): optimize hierarchical reliability from aggregated counts
# -----------------------------

def phi_objective_from_counts(
    phi: HierReliability,
    TP: torch.Tensor,  # [K]
    P:  torch.Tensor,  # [K]
    TN: torch.Tensor,  # [K]
    N:  torch.Tensor,  # [K]
    site_of_case: torch.LongTensor,  # [K]
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Negative MAP objective for phi given fixed expected counts from q.
    """
    device = phi.mu_alpha.device
    TP = TP.to(device); P = P.to(device); TN = TN.to(device); N = N.to(device)
    site_of_case = site_of_case.to(device)

    # gather site effect for each case
    a_case = phi.a_s[site_of_case]  # [K]
    b_case = phi.b_s[site_of_case]  # [K]

    alpha_k = torch.sigmoid(phi.mu_alpha + a_case + phi.u_k)  # [K]
    beta_k  = torch.sigmoid(phi.mu_beta  + b_case + phi.v_k)  # [K]

    # expected complete log-likelihood
    ll = TP * _safe_log(alpha_k, eps) + (P - TP) * _safe_log(1.0 - alpha_k, eps)
    ll = ll + TN * _safe_log(beta_k, eps) + (N - TN) * _safe_log(1.0 - beta_k, eps)
    ll = ll.sum()

    # MAP penalty
    pen = phi.penalty()
    return -(ll - pen)  # minimize


# -----------------------------
#  Training config + trainer
# -----------------------------

@dataclass
class EMConfig:
    em_iters: int = 8
    theta_epochs_per_em: int = 1
    phi_lbfgs_steps: int = 25
    lr_theta: float = 1e-4
    weight_decay_theta: float = 1e-5
    eps: float = 1e-6
    seed: int = 42


class HierEMTrainer:
    def __init__(
        self,
        net: nn.Module,
        phi: HierReliability,
        site_of_case: torch.LongTensor,  # [K]
        device: torch.device,
        cfg: EMConfig = EMConfig(),
        test_interval: int = 1,
        loss_fn: str = "bce",
    ):
        self.net = net.to(device)
        self.phi = phi.to(device)
        self.site_of_case = site_of_case.to(device)
        self.device = device
        self.cfg = cfg
        self.test_interval = test_interval

        if loss_fn == "bce":
            self.loss_fn = F.binary_cross_entropy_with_logits
        elif loss_fn == "dice":
            self.loss_fn = dice_loss
        elif loss_fn == "dice_ce":
            self.loss_fn = dice_ce_loss

        self.opt_theta = torch.optim.AdamW(
            self.net.parameters(),
            lr=cfg.lr_theta,
            weight_decay=cfg.weight_decay_theta,
        )

    def train_theta_one_epoch(self, loader, gamma: float = 0.5) -> float:
        self.net.train()
        total = 0.0
        n = 0

        for i, batch in enumerate(loader):
            x = batch["image"].to(self.device)
            y = batch["mask"].to(self.device)
            case_id = batch["case_id"].to(self.device).long()
            site_id = batch["site_id"].to(self.device).long()

            logits = self.net(x)  # [B,1,...]
            y1 = _ensure_1ch(y).float()
            # if i>10:
            #     break
            # E-step (local): compute q with current phi, but detach logits so q is fixed target
            with torch.no_grad():
                alpha, beta = self.phi.alpha_beta_for_batch(site_id, case_id)
                q = compute_posterior_q_from_logits(logits.detach(), y1, alpha, beta, eps=self.cfg.eps)
                
            # M-step (theta): fit logits to q (soft BCE)
            loss = gamma* self.loss_fn(logits, q) + (1-gamma)* self.loss_fn(logits, y1)

            self.opt_theta.zero_grad(set_to_none=True)
            loss.backward()
            self.opt_theta.step()

            total += float(loss.item()) * x.size(0)
            n += x.size(0)
   
        print(f"Within-EM segmentation model Loss: {total / max(n, 1):.4f}, alpha: {alpha.mean():.4f}, beta: {beta.mean():.4f}")
        return total / max(n, 1)

    @torch.no_grad()
    def aggregate_counts(self, loader, num_cases: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        One pass over the dataset to aggregate expected counts (TP,P,TN,N) per case.
        Returned tensors are on CPU for cheap phi optimization bookkeeping.
        """
        self.net.eval()

        TP = torch.zeros(num_cases, dtype=torch.float64, device="cpu")
        P  = torch.zeros(num_cases, dtype=torch.float64, device="cpu")
        TN = torch.zeros(num_cases, dtype=torch.float64, device="cpu")
        N  = torch.zeros(num_cases, dtype=torch.float64, device="cpu")

        for batch in loader:
            x = batch["image"].to(self.device)
            y = batch["mask"].to(self.device)
            case_id = batch["case_id"].to(self.device).long()
            site_id = batch["site_id"].to(self.device).long()

            logits = self.net(x)
            y1 = _ensure_1ch(y).float()

            alpha, beta = self.phi.alpha_beta_for_batch(site_id, case_id)
            q = compute_posterior_q_from_logits(logits, y1, alpha, beta, eps=self.cfg.eps)

            # per-sample sums
            tp_b = reduce_sum_per_sample(q * y1)                  # [B]
            p_b  = reduce_sum_per_sample(q)                       # [B]
            tn_b = reduce_sum_per_sample((1.0 - q) * (1.0 - y1))   # [B]
            n_b  = reduce_sum_per_sample(1.0 - q)                 # [B]

            # move to cpu + accumulate per case
            idx_cpu = case_id.detach().to("cpu")
            TP = scatter_add_1d(TP, idx_cpu, tp_b.detach().to("cpu", dtype=torch.float64))
            P  = scatter_add_1d(P,  idx_cpu, p_b.detach().to("cpu", dtype=torch.float64))
            TN = scatter_add_1d(TN, idx_cpu, tn_b.detach().to("cpu", dtype=torch.float64))
            N  = scatter_add_1d(N,  idx_cpu, n_b.detach().to("cpu", dtype=torch.float64))

        return TP, P, TN, N

    def update_phi_lbfgs(self, TP, P, TN, N) -> float:
        """
        Optimize phi using L-BFGS on aggregated counts (fixed q).
        """
        self.phi.train()
        opt_phi = torch.optim.LBFGS(self.phi.parameters(), lr=1.0, max_iter=self.cfg.phi_lbfgs_steps)

        def closure():
            opt_phi.zero_grad(set_to_none=True)
            loss = phi_objective_from_counts(
                self.phi, TP, P, TN, N, site_of_case=self.site_of_case, eps=self.cfg.eps
            )
            loss.backward()
            return loss

        loss = opt_phi.step(closure)
        # enforce centering explicitly (in addition to property centering) to avoid drift in raw params
        with torch.no_grad():
            self.phi.a_s_raw.sub_(self.phi.a_s_raw.mean())
            self.phi.b_s_raw.sub_(self.phi.b_s_raw.mean())
        return float(loss.item()) if isinstance(loss, torch.Tensor) else float(loss)



    def fit(self, train_loader, test_loader) -> Dict[str, list]:
        logs = {"theta_loss": [], "phi_loss": []}
        K = self.phi.K
        best_dice = 0
        for t in range(self.cfg.em_iters):
            # --- M-step (theta): train segmentation net for a few epochs with fixed phi
            for _ in range(self.cfg.theta_epochs_per_em):
                gamma = sigmoid_ramp(t, self.cfg.theta_epochs_per_em, max_val=0.5, k=10.0)
                theta_loss = self.train_theta_one_epoch(train_loader, gamma=gamma)
                if _%5==0:
                    res = self.validate(test_loader, early_stop=False)
                    if res["dice_mean"] > best_dice:
                        best_dice = res["dice_mean"]
                        save_p = f"{args.ckpt.replace('.pth', '_{t+1}.pth')}" if args.ckpt.endswith( ".pth") else f"{args.ckpt}/{args.name}_{t+1}_iter.pth"
                        self.save_checkpoint(save_p)
            logs["theta_loss"].append(theta_loss)

   
            # --- E-step (global): compute q and aggregate sufficient statistics
            TP, P, TN, N = self.aggregate_counts(train_loader, num_cases=K)

            # --- M-step (phi): update hierarchical reliability with fixed counts
            phi_loss = self.update_phi_lbfgs(TP, P, TN, N)
            logs["phi_loss"].append(phi_loss)
            print(f"[OuterEM {t+1}/{self.cfg.em_iters}] theta_loss={theta_loss:.4f}  phi_loss={phi_loss:.2f}")
            
            # if self.test_interval > 0:
            #     if (t+1) % self.test_interval == 0:
            #         res = self.validate(test_loader, early_stop=False) 
            #         save_p = f"{args.ckpt}" if args.ckpt.endswith(".pth") else f"{args.ckpt}/{args.name}_{t+1}.pth"
            #         self.save_checkpoint(save_p)

        return logs
    
    def save_checkpoint(self, path):
        torch.save({
            "net": self.net.state_dict(),
            "phi": self.phi.state_dict(),
        }, path)

    def validate(self, test_loader, early_stop: bool = False):
        res = validate_hier_em(self.net, test_loader, device=self.device, uncertainty_mode="entropy", early_stop=early_stop)
        print_validation_report(res)
        return res
    
    def test(self, test_loader, save_logs):
        res = validate_hier_em(self.net, test_loader, device=self.device, uncertainty_mode="entropy", early_stop=False, save_logs=save_logs)
        print_validation_report(res)
        return res

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--data_path_test", type=str, default=None)
    parser.add_argument("--test_loso", action="store_true")
    parser.add_argument("--phase", type=str, required=True)
    parser.add_argument("--test_interval", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--theta_epochs", type=int, default=20) # segment model update times
    parser.add_argument("--phi_steps", type=int, default=25) # phi update times
    parser.add_argument("--spatial_dims", type=int, default=3)  # 2 or 3
    parser.add_argument("--in_channels", type=int, default=3)
    parser.add_argument("--lambda_bce", type=float, default=0.5)
    parser.add_argument("--em_outer_iters", type=int, default=5)
    parser.add_argument("--ckpt", type=str, default="checkpoints")
    parser.add_argument("--name", type=str, default="multiset_EM")
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--loss_fn", type=str, default="dice")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--deterministic", action="store_true")
    return parser.parse_args()

def test(args):
    if args.test_loso:
        phase = "loso"
    else:
        phase = "test"
    test_path=args.data_path_test if args.data_path_test is not None else args.data_path
    print(test_path)
    test_ds = HierEMDataset(
        data_path=test_path,
        phase=phase,
        transform=make_val_transform_3d(),
        mimic_R=False,
        mask_reduce="reader",      # or "vote"
    reader_index=0,
    )

    K = len(test_ds.case_key_to_id)
    S = len(test_ds.site_key_to_id)
    site_of_case = torch.from_numpy(test_ds.site_of_case)  # [K], each case -> one site id

    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    # load checkpoint 
    cfg = EMConfig(em_iters=args.em_outer_iters, theta_epochs_per_em=args.theta_epochs, phi_lbfgs_steps=args.phi_steps, lr_theta=args.lr)
    ckpt = torch.load(os.path.join(args.ckpt), map_location=device, weights_only=True)   # <-- no weights_only
    phi_sd = ckpt["phi"]                                # state_dict

    # build the same phi module as training
    phi = HierReliability(num_sites=S, num_cases=K)   # or K_train_cases
    # phi.load_state_dict(phi_sd)
    # phi = phi.to(device)

    net = get_unet(args.spatial_dims, args.in_channels, 1).to(device)
    net.load_state_dict(ckpt["net"])  # if you want to load net too

    trainer = HierEMTrainer(
    net=net,
    phi=phi,
    site_of_case=site_of_case,
    device=device,
    cfg=cfg,
    test_interval=args.test_interval,
    loss_fn=args.loss_fn,
    )

   
    res = trainer.test(test_loader, save_logs=args.ckpt.split('/')[-1].split('.')[0]+phase)

    
def main(args):
    if not os.path.exists(args.ckpt):  
        os.makedirs(args.ckpt)
    # Datasets

    set_seed(args.seed, deterministic=args.deterministic)

    # DataLoader generator controls shuffle order deterministically
    g = torch.Generator()
    g.manual_seed(args.seed)

    train_ds = HierEMDataset(
    data_path=args.data_path,
    phase="train",
    transform=make_train_transform_3d(),
    mimic_R=False,
    mask_reduce="reader",      # or "vote"
    reader_index=0,
    )
    print(f"Training cases: {len(train_ds)}")
    val_path=args.data_path_test if args.data_path_test is not None else args.data_path
    val_ds = HierEMDataset(
        data_path=val_path,
        phase="test",
        transform=make_val_transform_3d(),
        mimic_R=False,
        mask_reduce="reader",      # or "vote"
    reader_index=0,
    )

    print(f"Validation cases: {len(val_ds)}")
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=1,
        pin_memory=True,
        generator=g,
        worker_init_fn=seed_worker,
    )
    K = len(train_ds.case_key_to_id)
    S = len(train_ds.site_key_to_id)
    site_of_case = torch.from_numpy(train_ds.site_of_case)  # [K], each case -> one site id

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=1,
        pin_memory=True,
        generator=g,
        worker_init_fn=seed_worker,
    )

    phi = HierReliability(
        num_sites=S,
        num_cases=K,
        init_alpha=0.90,
        init_beta=0.90,
        sigma_a=0.5, sigma_b=0.5,
        sigma_u=0.5, sigma_v=0.5,
        device=device,
    )

    cfg = EMConfig(em_iters=args.em_outer_iters, theta_epochs_per_em=args.theta_epochs, phi_lbfgs_steps=args.phi_steps, lr_theta=args.lr)

    net = get_unet(args.spatial_dims, args.in_channels, 1)
    trainer = HierEMTrainer(net=net, phi=phi, site_of_case=site_of_case, device=device, cfg=cfg, test_interval=args.test_interval, loss_fn=args.loss_fn)

    if train_loader is None:
        raise RuntimeError("Please provide train_loader with keys: image, mask, case_id, site_id.")

    logs = trainer.fit(train_loader, val_loader)
    print(logs)
    
# -----------------------------
#  Example usage (adapt to your project)
# -----------------------------
if __name__ == "__main__":

    args = parse_args()
    for k, v in sorted(vars(args).items()):
        print(f"{k}: {v}")
    # os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.phase == "train":
        main(args)
    elif args.phase == "test":
        test(args)
    # After training:
    # - segmentation probabilities at test time: sigmoid(net(x))
    # - site reliability (style): a_s, b_s  (centered)
    # - case difficulty: u_k, v_k
