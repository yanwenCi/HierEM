import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# You can replace this with your own UNet if you don’t want MONAI
try:
    from monai.networks.nets import UNet
    HAS_MONAI = True
except ImportError:
    HAS_MONAI = False
    print("MONAI not found, please install it or replace UNet with your own model.")



def get_unet(spatial_dims, in_channels, out_channels, features=[32*2**i for i in range(5)]):
    if not HAS_MONAI:
        raise RuntimeError("MONAI not available. Replace get_unet with your own model.")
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


