#!/usr/bin/env python3
"""
Region-growing segmentation based on dual scalar thresholds
and 4-connected neighbourhood connectivity.

The algorithm assigns grain IDs to connected pixels satisfying:

    |scalar_field1 - reference_value_1| <= thresh_chi
    |scalar_field2 - reference_value_2| <= thresh_mu

Seed points are defined by a binary mask and optionally filtered
by a KAM threshold.
"""

import numpy as np
from collections import deque
from typing import Optional


def region_growing(
    scalar_field1: np.ndarray,
    scalar_field2: np.ndarray,
    grain_mask: np.ndarray,
    kam: np.ndarray,
    kam_thresh: float,
    euclidean_distance_thresh: float,
    grain_field: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Perform 2D region-growing segmentation.

    Parameters
    ----------
    scalar_field1 : ndarray
        First scalar field (e.g., chi).
    scalar_field2 : ndarray
        Second scalar field (e.g., mu).
    grain_mask : ndarray (bool)
        Binary mask defining valid pixels for grain growth.
    thresh_chi : float
        Threshold for scalar_field1.
    thresh_mu : float
        Threshold for scalar_field2.
    grain_field : ndarray, optional
        Existing grain segmentation map. If None, a new map is created.
    kam : ndarray, optional
        Kernel Average Misorientation (KAM) map for filtering.
    kam_thresh : float, optional
        Maximum allowed KAM value for inclusion.

    Returns
    -------
    grain_field : ndarray
        Integer-labelled grain segmentation map.
    """

    # ------------------------------------------------------------------
    # Input validation
    # ------------------------------------------------------------------
    image_shape = scalar_field1.shape
    if not (
        scalar_field2.shape == image_shape
        and grain_mask.shape == image_shape
    ):
        raise ValueError("All input arrays must have identical shape.")

    grain_mask = (~((scalar_field1 == 0) & (scalar_field2 == 0))) & grain_mask
    scalar_field1=np.where(grain_mask,scalar_field1,0)
    scalar_field2=np.where(grain_mask,scalar_field2,0)


    if kam is not None:
        if kam.shape != image_shape:
            raise ValueError("KAM array must have identical shape.")
        if kam_thresh is None:
            raise ValueError("kam_thresh must be provided if kam is used.")

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------
    if grain_field is None:
        grain_field = np.zeros(image_shape, dtype=np.int32)
        grain_id = 0
        already_used = np.zeros(image_shape, dtype=bool)
        
    else:
        grain_field = grain_field.copy()
        grain_id = int(np.max(grain_field))
        already_used = np.where(grain_field > 0, True, False)

    # 4-connected neighbourhood (2D)
    NEIGHBOURS = [
    (1,0), (-1,0), (0,1), (0,-1),   # horizontal + vertical
    (1,1), (1,-1), (-1,1), (-1,-1)  # diagonals
]

    # ------------------------------------------------------------------
    # Seed selection
    # ------------------------------------------------------------------
    seed_x, seed_y = np.nonzero(grain_mask)

    for x, y in zip(seed_x, seed_y):
        
        if already_used[x, y]:
            continue
        #if (x,y)==(192,747):
        #    print("debug")
        #    print (kam[x,y])
        if grain_field[x, y] > 0:
            continue
        if not grain_mask[x, y] > 0:
            continue
        if kam is not None and kam[x, y] > kam_thresh:  
            continue
        # Start new grain
        grain_id += 1
        reference_value_1 = scalar_field1[x, y]
        reference_value_2 = scalar_field2[x, y]

        queue = deque([(x, y, reference_value_1, reference_value_2)])

        #global_ref_1 = reference_value_1
        #global_ref_2 = reference_value_2
        # ------------------------------------------------------------------
        # Breadth-first region growth
        # ------------------------------------------------------------------
        while queue:

            i, j, ref_1, ref_2 = queue.popleft()
            if already_used[i, j]:
                continue

            # Threshold criteria

            euclidean_distance = np.sqrt((scalar_field1[i, j] - ref_1) ** 2 + (scalar_field2[i, j] - ref_2) ** 2)
            if euclidean_distance > euclidean_distance_thresh:
                continue

            #if abs(scalar_field1[i, j] - ref_1) > thresh_chi:
            #    continue

            #if abs(scalar_field2[i, j] - ref_2) > thresh_mu:
            #    continue
            
            #if abs(scalar_field1[i, j] - global_ref_1) > thresh_chi_global:
            #    continue

            #if abs(scalar_field2[i, j] - global_ref_2) > thresh_mu_global:
            #    continue

            # Accept pixel
            already_used[i, j] = True
            grain_field[i, j] = grain_id

            new_ref_1 = scalar_field1[i, j]
            new_ref_2 = scalar_field2[i, j]

            # Explore neighbours
            for di, dj in NEIGHBOURS:
                ni, nj = i + di, j + dj

                # Boundary check
                if not (0 <= ni < image_shape[0] and
                        0 <= nj < image_shape[1]):
                    continue

                if already_used[ni, nj]:
                    continue

                if grain_field[ni, nj] >0:
                    continue

                if not grain_mask[ni, nj]:
                    continue

                if kam is not None and kam[ni, nj] > kam_thresh:
                    continue

                queue.append((ni, nj, new_ref_1, new_ref_2))

    return grain_field