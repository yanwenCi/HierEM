import numpy as np
from scipy.ndimage import distance_transform_edt


def simulate_multi_readers_from_single_mask(
    mask,
    num_readers=3,
    fn_range=(0.05, 0.15),    # fraction of positives in boundary band to flip to 0
    fp_range=(0.01, 0.05),    # fraction of negatives in boundary band to flip to 1
    boundary_width=3,         # in voxels
    random_state=None,
):
    """
    Generate synthetic multi-reader masks from a single binary mask.

    Parameters
    ----------
    mask : np.ndarray
        Binary ground-truth mask, shape (...), values {0,1}.
        Can be 2D (H,W) or 3D (H,W,D).
    num_readers : int
        Number of synthetic readers to simulate.
    fn_range : (float, float)
        Range of false negative rates within the boundary band (per reader).
    fp_range : (float, float)
        Range of false positive rates within the boundary band (per reader).
    boundary_width : int
        Width (in voxels) around the boundary where errors are more likely.
    random_state : int or None
        Seed for reproducibility.

    Returns
    -------
    masks_readers : np.ndarray
        Array of shape (R, *mask.shape) with synthetic reader masks.
    """

    rng = np.random.default_rng(random_state)
    m = (mask > 0.5).astype(np.uint8)  # ensure 0/1
    shape = m.shape

    # Distance transform inside and outside
    # dist_in: distance of foreground voxels to nearest background
    # dist_out: distance of background voxels to nearest foreground
    dist_in = distance_transform_edt(m)
    dist_out = distance_transform_edt(1 - m)

    # Define boundary band: voxels within boundary_width on either side
    boundary_band = (dist_in <= boundary_width) | (dist_out <= boundary_width)

    # Indices of boundary positives and negatives
    boundary_pos_idx = np.where(boundary_band & (m == 1))
    boundary_neg_idx = np.where(boundary_band & (m == 0))

    masks_readers = np.zeros((num_readers,) + shape, dtype=np.uint8)

    for r in range(num_readers):
        mr = m.copy()

        # Draw per-reader FN/FP rates from ranges
        fn_rate = rng.uniform(*fn_range)
        fp_rate = rng.uniform(*fp_range)

        # --- False negatives: flip some boundary positives to 0 ---
        n_pos = len(boundary_pos_idx[0])
        if n_pos > 0 and fn_rate > 0:
            n_fn = int(fn_rate * n_pos)
            if n_fn > 0:
                chosen = rng.choice(n_pos, size=n_fn, replace=False)
                fp_idx = tuple(idx[chosen] for idx in boundary_pos_idx)
                mr[fp_idx] = 0

        # --- False positives: flip some boundary negatives to 1 ---
        n_neg = len(boundary_neg_idx[0])
        if n_neg > 0 and fp_rate > 0:
            n_fp = int(fp_rate * n_neg)
            if n_fp > 0:
                chosen = rng.choice(n_neg, size=n_fp, replace=False)
                fn_idx = tuple(idx[chosen] for idx in boundary_neg_idx)
                mr[fn_idx] = 1

        masks_readers[r] = mr

    return masks_readers
