# ===========================
# Dataset
# ===========================
import os
import numpy as np
import torch
from torch.utils.data import Dataset
import nibabel as nib
from scipy.ndimage import binary_dilation, binary_erosion
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.ndimage import affine_transform
import cv2

def random_affine_3d_mask(mask, rng,
                          max_rot_deg=5.0,
                          scale_range=(0.9, 1.1),
                          shear_range=(-0.05, 0.05),
                          max_trans=2):
    """
    Apply a random small 3D affine transform (rotation + scale + shear + translation)
    to a binary 3D mask. Returns a binary mask of the same shape.

    mask: (H, W, D), values {0,1}
    """
    m = (mask > 0.5).astype(float)
    H, W, D = m.shape

    # Center of the volume
    center = np.array([(H - 1) / 2.0, (W - 1) / 2.0, (D - 1) / 2.0])

    # --------- random rotation (in radians) ----------
    angles = np.deg2rad(rng.uniform(-max_rot_deg, max_rot_deg, size=3))
    ax, ay, az = angles

    Rx = np.array([[1, 0, 0],
                   [0, np.cos(ax), -np.sin(ax)],
                   [0, np.sin(ax),  np.cos(ax)]])

    Ry = np.array([[ np.cos(ay), 0, np.sin(ay)],
                   [0,           1,          0],
                   [-np.sin(ay), 0, np.cos(ay)]])

    Rz = np.array([[np.cos(az), -np.sin(az), 0],
                   [np.sin(az),  np.cos(az), 0],
                   [0,           0,          1]])

    R = Rz @ Ry @ Rx   # combined rotation

    # --------- random scaling ----------
    sx, sy, sz = rng.uniform(scale_range[0], scale_range[1], size=3)
    S = np.diag([sx, sy, sz])

    # --------- random shear ----------
    sh_xy, sh_xz, sh_yz = rng.uniform(shear_range[0], shear_range[1], size=3)
    Sh = np.array([[1,    sh_xy, sh_xz],
                   [0.0,  1,     sh_yz],
                   [0.0,  0.0,   1]])

    # Total linear transform A (order doesn’t have to be perfect, this is just local variation)
    A = Sh @ S @ R

    # --------- random translation (in voxels) ----------
    t = rng.integers(-max_trans, max_trans + 1, size=3).astype(float)

    # For affine_transform we need x_in = M @ x_out + b
    # We want: x_out = A @ (x_in - c) + c + t
    # => x_in = A^{-1} @ (x_out - c - t) + c
    # => M = A^{-1}, b = c - A^{-1} @ (c + t)
    A_inv = np.linalg.inv(A)
    M = A_inv
    b = center - A_inv @ (center + t)

    transformed = affine_transform(
        m,
        M,
        offset=b,
        order=0,          # nearest neighbour for masks
        mode="constant",
        cval=0.0,
        output_shape=m.shape,
    )

    return (transformed > 0.5).astype(np.uint8)


def simulate_multi_readers_from_single_mask(
    mask,
    num_readers=2,
    max_rot_deg=5.0,
    scale_range=(0.9, 1.1),
    shear_range=(-0.05, 0.05),
    max_trans=2,
    random_state=None,
):
    """
    Generate 3D synthetic multi-reader masks via affine shape changes
    (rotation + scale + shear + translation).

    mask : (H, W, D) binary GT
    Returns: array of shape (1 + num_readers, H, W, D)
      readers[0] = original GT
      readers[1:] = synthetic readers
    """
    rng = np.random.default_rng(random_state)
    m = (mask > 0.5).astype(np.uint8)
    H, W, D = m.shape

    readers = np.zeros((1 + num_readers, H, W, D), dtype=np.uint8)
    readers[0] = m
    for r in range(1, 1 + num_readers):
        readers[r] = random_affine_3d_mask(
            m,
            rng=rng,
            max_rot_deg=max_rot_deg,
            scale_range=scale_range,
            shear_range=shear_range,
            max_trans=max_trans,
        )
    return readers

class MultiReaderDataset(Dataset):
    """
    Expects:
      - image_dir: .npy images, shape (C, H, W, D) or (C, H, W)
      - mask_dir:  .npy multi-reader masks, shape (R, H, W, D) or (R, H, W)
      - Filenames match between folders.
    """

    def __init__(self, data_path, phase, transform=None, mimic_R=False):
        self.data_path = data_path
        self.phase = phase
        self.transform = transform
        self.files = open(os.path.join(data_path, f'{phase}.txt'), 'r').readlines()

        self.mimic_R = mimic_R
    
    def __len__(self):
        return len(self.files)


    def _load_image(self, img_path, add_channel=True):
        if img_path.endswith('.npy'):
            image = np.load(img_path).astype(np.float32)
            if add_channel:
                image = image[np.newaxis, ...]
            return image
        elif img_path.endswith('.nii.gz') or img_path.endswith('.nii'):
            image = nib.load(img_path).get_fdata().astype(np.float32)
            if add_channel:
                image = image[np.newaxis, ...]
            return image
        else:
            raise ValueError(f"Unsupported image format: {img_path}")

    def __getitem__(self, idx):
        parts = self.files[idx].split(' ')
        parts = [p for p in parts if p != '']
        img_paths = parts[:3]
        mask_path = self.files[idx].strip().split(' ')[-1]

        images = [self._load_image(img_path, add_channel=True) for img_path in img_paths]
        masks = self._load_image(mask_path, add_channel=True)
        masks[masks > 0] = 1
        if self.mimic_R:
            masks = simulate_multi_readers_from_single_mask(masks.squeeze(0))

        # to torch
        # print(masks.shape)
        images = [torch.from_numpy(image) for image in images]
        masks = torch.from_numpy(masks)
        
        # print(masks.max(), masks.min(), mask_path)

        image_cat = torch.cat(images, dim=0).float()
        # print(image_cat.shape, masks.shape)
        # Optional: add channel dim to masks if needed (we’ll handle later)
        # transform could do augmentation, but must keep alignment
        if self.transform is not None:
            image_cat, masks = self.transform(image_cat, masks)

        # cv2.imwrite('image_cat.png', image_cat[0,:,:,32].numpy())
        # cv2.imwrite('masks1.png', np.concatenate([masks[1,:,:,32].numpy()*255,masks[0,:,:,32].numpy()*255],axis=1))
        return image_cat, masks.float()  # image: (C, ...), masks: (R, ...)



