import numpy as np


def mean_com(
    grain_field: np.ndarray,
    grain_mask: np.ndarray,
    scalar_field1: np.ndarray,
    scalar_field2: np.ndarray,
):
    """
    Compute per-grain mean values of two scalar fields and
    map the grain averages back onto the image.

    Each pixel belonging to a grain receives the mean value
    of that grain computed over valid pixels only.

    Parameters
    ----------
    grain_field : (H, W) ndarray of int
        Grain label map. Label 0 is treated as background.

    grain_mask : (H, W) ndarray of bool
        Mask defining pixels allowed for statistics.

    scalar_field1, scalar_field2 : (H, W) ndarray
        Scalar fields from which grain averages are computed.

    Returns
    -------
    mean_field1, mean_field2 : (H, W) ndarray of float
        Images where each grain pixel contains the mean
        scalar value of its grain.
        Invalid/background pixels are set to 0.

    Notes
    -----
    Uses `np.bincount` for O(N) grouped statistics.
    Much faster than looping over grains.
    """

    # ---------- sanity checks ----------
    if grain_field.shape != scalar_field1.shape:
        raise ValueError("All input arrays must have identical shapes.")

    if grain_field.dtype.kind not in "iu":
        raise TypeError("grain_field must contain integer labels.")

    # ---------- define valid pixels ----------
    # remove pixels where both scalars are zero
    valid = (
        (grain_field != 0)
        & grain_mask
        & ~((scalar_field1 == 0) & (scalar_field2 == 0))
    )

    # flatten valid labels
    labels = grain_field[valid]

    if labels.size == 0:
        # nothing valid → return zeros
        shape = grain_field.shape
        return np.zeros(shape), np.zeros(shape)

    # ---------- accumulate sums per grain ----------
    sums1 = np.bincount(labels, weights=scalar_field1[valid])
    sums2 = np.bincount(labels, weights=scalar_field2[valid])
    counts = np.bincount(labels)

    # ---------- compute means safely ----------
    means1 = np.divide(
        sums1,
        counts,
        out=np.zeros_like(sums1, dtype=float),
        where=counts > 0,
    )

    means2 = np.divide(
        sums2,
        counts,
        out=np.zeros_like(sums2, dtype=float),
        where=counts > 0,
    )

    # ---------- map means back to image ----------
    mean_field1 = means1[grain_field]
    mean_field2 = means2[grain_field]

    # remove invalid pixels
    mean_field1[~valid] = 0.0
    mean_field2[~valid] = 0.0

    return mean_field1, mean_field2