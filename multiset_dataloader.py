
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple, Union

import torch
import torch.nn.functional as F
import os
import re
import numpy as np
import nibabel as nib
from torch.utils.data import Dataset


# -----------------------------
# Helpers: default parsers
# -----------------------------

def default_case_key_from_paths(img_paths, mask_path):
    """
    Default case key = base filename (mask preferred).
    You can replace this with your own parsing logic.
    """
    # base = os.path.basename(mask_path)
    # base = re.sub(r"\.nii\.gz$|\.nii$|\.npy$", "", base)
    base = mask_path.split('/')[-2]
    return base

def default_site_key_from_path(mask_path):
    """
    Default site key = parent folder name of the mask file.
    e.g. /data/SiteA/case001_mask.npy -> 'SiteA'
    If your structure differs, replace this function.
    """
    # parent = os.path.basename(os.path.dirname(mask_path))
    parent = mask_path.split('/')[-4]
    return parent if parent else "site0"

def _load_image_any(img_path, add_channel=True):
    if img_path.endswith(".npy"):
        image = np.load(img_path).astype(np.float32)
        if add_channel:
            image = image[np.newaxis, ...]
        return image
    elif img_path.endswith(".nii.gz") or img_path.endswith(".nii"):
        image = nib.load(img_path).get_fdata().astype(np.float32)
        if add_channel:
            image = image[np.newaxis, ...]
        return image
    else:
        raise ValueError(f"Unsupported image format: {img_path}")


# -----------------------------
# Dataset for Hier-EM (single mask per case + site_id + case_id)
# -----------------------------

class HierEMDataset(Dataset):
    """
    Expected .txt line format (same as yours):
        <img1> <img2> <img3> <mask>
    where mask can be:
        - single mask: shape (H,W,D) or (1,H,W,D)
        - multi-reader: shape (R,H,W,D) or (R,H,W)  (optional)

    Output per item (dict):
        {
          "image":   FloatTensor [C, ...]      (C=3 in your case),
          "mask":    FloatTensor [1, ...]      (binary 0/1),
          "case_id": LongTensor  scalar,
          "site_id": LongTensor  scalar,
        }

    If your mask file contains multiple readers (R, ...), this class will convert it to a single observed Y
    in one of the following ways:

    - mask_reduce="reader" : pick one reader index (fixed) as Y (recommended if you want "single contour per site")
    - mask_reduce="vote"   : majority vote across readers -> Y
    - mask_reduce="union"  : union across readers -> Y

    If mimic_R=True and you generate simulated multi-readers, use mask_reduce="reader" or "vote" afterwards.
    """

    def __init__(
        self,
        data_path: str,
        phase: str,
        transform=None,
        mimic_R: bool = False,
        mask_reduce: str = "reader",     # "reader" | "vote" | "union"
        reader_index: int = 0,           # used if mask_reduce="reader"
        case_key_fn=default_case_key_from_paths,
        site_key_fn=default_site_key_from_path,
        simulate_multi_readers_from_single_mask=None,  # pass your function here if needed
    ):
        super().__init__()
        self.data_path = data_path
        self.phase = phase
        self.transform = transform
        self.mimic_R = mimic_R
        self.mask_reduce = mask_reduce
        self.reader_index = int(reader_index)
        self.case_key_fn = case_key_fn
        self.site_key_fn = site_key_fn
        self.simulate_multi_readers_from_single_mask = simulate_multi_readers_from_single_mask

        txt_path = os.path.join(data_path, f"{phase}.txt")
        self.lines = open(txt_path, "r").read().splitlines()

        # Pre-parse items and build stable id maps (case_id, site_id).
        items = []
        case_keys = []
        site_keys = []
        for ln in self.lines:
            parts = ln.strip().split(" ")
            parts = [p for p in parts if p != '']
            if len(parts) < 4:
                raise ValueError(f"Bad line (need 4+ fields): {ln}")
            img_paths = parts[:3]
            mask_path = parts[-1]
            if len(parts) != 5:
                print(parts)
            case_key = self.case_key_fn(img_paths, mask_path)
            site_key = self.site_key_fn(mask_path)
           
            items.append((img_paths, mask_path, case_key, site_key))
            case_keys.append(case_key)
            site_keys.append(site_key)

        self.items = items

        # map keys to ids
        self.case_key_to_id = {k: i for i, k in enumerate(sorted(set(case_keys)))}
        self.site_key_to_id = {k: i for i, k in enumerate(sorted(set(site_keys)))}

        # per-item ids
        self.case_ids = [self.case_key_to_id[it[2]] for it in self.items]
        self.site_ids = [self.site_key_to_id[it[3]] for it in self.items]
        # print(np.unique(self.case_ids))
        # print(np.unique(self.site_ids))
        # site_of_case: required by the hierarchical model (each case belongs to one site)
        # If the same case_key appears with multiple site_keys, we pick the most frequent.
        K = len(self.case_key_to_id)
        S = len(self.site_key_to_id)
        counts = np.zeros((K, S), dtype=np.int64)

        for cid, sid in zip(self.case_ids, self.site_ids):
            counts[cid, sid] += 1
       
        self.site_of_case = counts.argmax(axis=1).astype(np.int64)  # [K]

    def __len__(self):
        return len(self.items)

    def _reduce_to_single_mask(self, masks: np.ndarray) -> np.ndarray:
        """
        Input `masks` can be:
          - (1, H, W, D) or (H, W, D)
          - (R, H, W, D)  multi-reader
        Output:
          - (1, H, W, D)  binary float32
        """
        if masks.ndim >= 3 and masks.shape[0] == 1:
            # already (1, ...)
            y = masks
        elif masks.ndim >= 3 and masks.shape[0] > 1:
            # multi-reader: (R, ...)
            R = masks.shape[0]
            if self.mask_reduce == "reader":
                ridx = min(max(self.reader_index, 0), R - 1)
                y = masks[ridx : ridx + 1, ...]
            elif self.mask_reduce == "vote":
                # majority vote; ties -> 1 if >= 0.5
                y = (masks.mean(axis=0, keepdims=True) >= 0.5).astype(np.float32)
            elif self.mask_reduce == "union":
                y = (masks.max(axis=0, keepdims=True) > 0).astype(np.float32)
            else:
                raise ValueError(f"Unknown mask_reduce={self.mask_reduce}")
        else:
            # e.g. (H,W,D) or (H,W)
            y = masks[np.newaxis, ...]
        y = (y > 0).astype(np.float32)
        return y

    def __getitem__(self, idx: int):
        img_paths, mask_path, _, _ = self.items[idx]
        case_id = self.case_ids[idx]
        site_id = self.site_ids[idx]

        # load 3 modalities (each -> [1, ...]) then cat -> [3, ...]
        images = [_load_image_any(p, add_channel=True) for p in img_paths]
        image_cat = torch.from_numpy(np.concatenate(images, axis=0)).float()  # [3, ...]

        # load mask (could be single or multi-reader)
        masks_np = _load_image_any(mask_path, add_channel=True)  # could be [1,...] or [R,...] depending on file
        masks_np[masks_np > 0] = 1

        # optional: simulate multi-readers from single mask
        if self.mimic_R:
            if self.simulate_multi_readers_from_single_mask is None:
                raise ValueError("mimic_R=True but simulate_multi_readers_from_single_mask is None.")
            # your simulate function in original code expects squeeze(0) -> (H,W,D) and returns (R,H,W,D)
            masks_np = self.simulate_multi_readers_from_single_mask(masks_np.squeeze(0))
            if masks_np.ndim == 3:
                masks_np = masks_np[np.newaxis, ...]  # safety
            # ensure it's (R,...) now; do NOT add extra channel

        # reduce to a single observed label Y (shape [1,...])
        y_np = self._reduce_to_single_mask(masks_np)
        y = torch.from_numpy(y_np).to(torch.float32)  # [1,...], long tensor

        # transform (must keep alignment of image + mask)
        if self.transform is not None:
            image_cat, y = self.transform(image_cat, y)

        return {
            "image": image_cat,                         # FloatTensor [C,...]
            "mask": y,                                  # FloatTensor [1,...]
            "case_id": torch.tensor(case_id).long(),    # LongTensor []
            "site_id": torch.tensor(site_id).long(),    # LongTensor []
        }


# -----------------------------
# Collate (optional): stacks dict items
# -----------------------------
def hierem_collate(batch):
    out = {}
    for k in batch[0].keys():
        if k in ("image", "mask"):
            out[k] = torch.stack([b[k] for b in batch], dim=0)
        else:
            out[k] = torch.stack([b[k] for b in batch], dim=0).view(-1)
    return out

"""
Transforms for HierEMDataset.

Goal:
- Apply the SAME spatial transform to image (C,...) and mask (1,...).
- Keep mask binary (0/1) after interpolation.
- Work for both 2D (C,H,W) and 3D (C,H,W,D) tensors.

This is a simple PyTorch-only transform (no MONAI dependency).
If you already use MONAI transforms, tell me and I’ll rewrite in MONAI Compose style.
"""



def _is_3d(x: torch.Tensor) -> bool:
    # x: [C,H,W] or [C,H,W,D]
    return x.dim() == 4

def _rand_bool(p: float) -> bool:
    return torch.rand(()) < p

def _ensure_shape(img: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    # img: [C,...], mask: [1,...]
    if img.dim() not in (3, 4):
        raise ValueError(f"image must be [C,H,W] or [C,H,W,D], got {tuple(img.shape)}")
    if mask.dim() == img.dim() - 1:
        # mask [H,W] or [H,W,D] -> add channel
        mask = mask.unsqueeze(0)
    if mask.dim() != img.dim():
        raise ValueError(f"mask dims mismatch: image {tuple(img.shape)}, mask {tuple(mask.shape)}")
    if mask.size(0) != 1:
        raise ValueError(f"mask must be single-channel [1,...], got {tuple(mask.shape)}")
    if img.shape[1:] != mask.shape[1:]:
        raise ValueError(f"spatial shape mismatch: image {tuple(img.shape)}, mask {tuple(mask.shape)}")
    return img, mask


@dataclass
class RandomFlip:
    p: float = 0.5
    flip_x: bool = True  # H
    flip_y: bool = True  # W
    flip_z: bool = True  # D (only if 3D)

    def __call__(self, img: torch.Tensor, mask: torch.Tensor):
        img, mask = _ensure_shape(img, mask)
        # spatial dims start at 1
        if self.flip_x and _rand_bool(self.p):
            img = torch.flip(img, dims=(1,))
            mask = torch.flip(mask, dims=(1,))
        if self.flip_y and _rand_bool(self.p):
            img = torch.flip(img, dims=(2,))
            mask = torch.flip(mask, dims=(2,))
        if _is_3d(img) and self.flip_z and _rand_bool(self.p):
            img = torch.flip(img, dims=(3,))
            mask = torch.flip(mask, dims=(3,))
        return img, mask


@dataclass
class RandomIntensityShiftScale:
    """
    Per-channel affine intensity transform: x' = x * scale + shift.
    Keeps mask unchanged.
    """
    p: float = 0.8
    shift: float = 0.1
    scale: float = 0.1

    def __call__(self, img: torch.Tensor, mask: torch.Tensor):
        img, mask = _ensure_shape(img, mask)
        if not _rand_bool(self.p):
            return img, mask
        # broadcast per-channel
        c = img.size(0)
        shift = (torch.rand(c, device=img.device) * 2 - 1) * self.shift
        scale = 1.0 + (torch.rand(c, device=img.device) * 2 - 1) * self.scale
        # reshape to [C,1,1,(1)]
        view = [c] + [1] * (img.dim() - 1)
        img = img * scale.view(*view) + shift.view(*view)
        return img, mask


@dataclass
class RandomGamma:
    """
    Gamma augmentation on normalized intensity range.
    If your mpMRI is not normalized, do normalization before this transform.
    """
    p: float = 0.3
    gamma_range: Tuple[float, float] = (0.7, 1.5)
    eps: float = 1e-6

    def __call__(self, img: torch.Tensor, mask: torch.Tensor):
        img, mask = _ensure_shape(img, mask)
        if not _rand_bool(self.p):
            return img, mask
        gamma = torch.empty((), device=img.device).uniform_(*self.gamma_range).item()

        # apply per-channel based on min/max (robustness)
        # x' = ( (x - min) / (max - min) )^gamma * (max-min) + min
        c = img.size(0)
        flat = img.reshape(c, -1)
        mn = flat.min(dim=1).values
        mx = flat.max(dim=1).values
        rng = (mx - mn).clamp_min(self.eps)

        view = [c] + [1] * (img.dim() - 1)
        x01 = (img - mn.view(*view)) / rng.view(*view)
        img = (x01.clamp(0, 1) ** gamma) * rng.view(*view) + mn.view(*view)
        return img, mask


@dataclass
class RandomCropByForeground:
    """
    Random crop centered around lesion foreground with some probability,
    otherwise random crop.

    For 3D, crop_size = (H,W,D); for 2D, crop_size = (H,W).
    """
    crop_size: Union[Tuple[int, int], Tuple[int, int, int]]
    p_fg: float = 0.7

    def __call__(self, img: torch.Tensor, mask: torch.Tensor):
        img, mask = _ensure_shape(img, mask)
        spatial = img.shape[1:]
        if _is_3d(img):
            if len(self.crop_size) != 3:
                raise ValueError("3D image but crop_size is not 3-tuple")
            ch, cw, cd = self.crop_size
            H, W, D = spatial
            ch = min(ch, H); cw = min(cw, W); cd = min(cd, D)
        else:
            if len(self.crop_size) != 2:
                raise ValueError("2D image but crop_size is not 2-tuple")
            ch, cw = self.crop_size
            H, W = spatial
            ch = min(ch, H); cw = min(cw, W)

        # choose center
        use_fg = _rand_bool(self.p_fg) and (mask.sum() > 0)
        if use_fg:
            # sample a random foreground voxel
            fg = (mask[0] > 0.5).nonzero(as_tuple=False)
            idx = fg[torch.randint(len(fg), (1,)).item()]
            # idx is [H,W] or [H,W,D] coordinates
        else:
            # random center
            if _is_3d(img):
                idx = torch.tensor([
                    torch.randint(0, H, (1,)).item(),
                    torch.randint(0, W, (1,)).item(),
                    torch.randint(0, D, (1,)).item(),
                ], device=mask.device)
            else:
                idx = torch.tensor([
                    torch.randint(0, H, (1,)).item(),
                    torch.randint(0, W, (1,)).item(),
                ], device=mask.device)

        # compute start indices
        if _is_3d(img):
            cy, cx, cz = int(idx[0]), int(idx[1]), int(idx[2])
            y0 = max(0, min(H - ch, cy - ch // 2))
            x0 = max(0, min(W - cw, cx - cw // 2))
            z0 = max(0, min(D - cd, cz - cd // 2))
            img = img[:, y0:y0+ch, x0:x0+cw, z0:z0+cd]
            mask = mask[:, y0:y0+ch, x0:x0+cw, z0:z0+cd]
        else:
            cy, cx = int(idx[0]), int(idx[1])
            y0 = max(0, min(H - ch, cy - ch // 2))
            x0 = max(0, min(W - cw, cx - cw // 2))
            img = img[:, y0:y0+ch, x0:x0+cw]
            mask = mask[:, y0:y0+ch, x0:x0+cw]

        return img, mask


@dataclass
class Resize:
    """
    Resize image and mask to target spatial size.
    Uses bilinear/trilinear for image; nearest for mask.
    """
    out_size: Union[Tuple[int, int], Tuple[int, int, int]]

    def __call__(self, img: torch.Tensor, mask: torch.Tensor):
        img, mask = _ensure_shape(img, mask)
        is3d = _is_3d(img)

        # add batch dim
        img_b = img.unsqueeze(0)
        mask_b = mask.unsqueeze(0)

        if is3d:
            img_b = F.interpolate(img_b, size=self.out_size, mode="trilinear", align_corners=False)
            mask_b = F.interpolate(mask_b, size=self.out_size, mode="nearest")
        else:
            img_b = F.interpolate(img_b, size=self.out_size, mode="bilinear", align_corners=False)
            mask_b = F.interpolate(mask_b, size=self.out_size, mode="nearest")

        img = img_b.squeeze(0)
        mask = mask_b.squeeze(0)

        # keep binary mask
        mask = (mask > 0.5).float()
        return img, mask


@dataclass
class NormalizePerChannel:
    """
    Z-score normalize each channel independently.
    """
    eps: float = 1e-6

    def __call__(self, img: torch.Tensor, mask: torch.Tensor):
        img, mask = _ensure_shape(img, mask)
        c = img.size(0)
        flat = img.reshape(c, -1)
        mean = flat.mean(dim=1)
        std = flat.std(dim=1).clamp_min(self.eps)

        view = [c] + [1] * (img.dim() - 1)
        img = (img - mean.view(*view)) / std.view(*view)
        return img, mask


class ComposePair:
    """
    Compose for paired transforms (img, mask) -> (img, mask)
    """
    def __init__(self, transforms):
        self.transforms = list(transforms)

    def __call__(self, img: torch.Tensor, mask: torch.Tensor):
        for t in self.transforms:
            img, mask = t(img, mask)
        return img, mask


# -----------------------------
# Recommended transform presets
# -----------------------------

def make_train_transform_3d(
    crop_size=(160, 160, 64),
    do_resize: Optional[Tuple[int, int, int]] = None,
):
    ts = [
        NormalizePerChannel(),
        # RandomCropByForeground(crop_size=crop_size, p_fg=0.7),
        RandomFlip(p=0.2, flip_x=True, flip_y=True, flip_z=True),
        RandomIntensityShiftScale(p=0.2, shift=0.1, scale=0.1),
        RandomGamma(p=0.2, gamma_range=(0.7, 1.5)),
    ]
    if do_resize is not None:
        ts.insert(1, Resize(out_size=do_resize))  # usually resize before crop; adjust as you prefer
    return ComposePair(ts)


def make_val_transform_3d(
    crop_size=(160, 160, 64),
    do_resize: Optional[Tuple[int, int, int]] = None,
):
    ts = [NormalizePerChannel()]
    if do_resize is not None:
        ts.append(Resize(out_size=do_resize))
    # often for val you do center crop; here we just reuse RandomCrop with p_fg=0 (pure random) is not ideal
    # simplest: no crop, or resize only. If you need center-crop, tell me your desired strategy.
    return ComposePair(ts)


# -----------------------------
# How to use with the training code 
# -----------------------------
"""
from torch.utils.data import DataLoader

ds = HierEMDataset(
    data_path=...,
    phase="train",
    transform=...,
    mimic_R=False,
    mask_reduce="reader",      # or "vote"
    reader_index=0,
    site_key_fn=default_site_key_from_path,   # replace if needed
    case_key_fn=default_case_key_from_paths,  # replace if needed
    simulate_multi_readers_from_single_mask=simulate_multi_readers_from_single_mask,  # if mimic_R=True
)

train_loader = DataLoader(ds, batch_size=2, shuffle=True, num_workers=4, collate_fn=hierem_collate)

K = len(ds.case_key_to_id)
S = len(ds.site_key_to_id)
site_of_case = torch.from_numpy(ds.site_of_case)  # [K], each case -> one site id

phi = HierReliability(num_sites=S, num_cases=K, ...)
trainer = HierEMTrainer(net=net, phi=phi, site_of_case=site_of_case, device=device, cfg=cfg)
trainer.fit(train_loader)
"""
