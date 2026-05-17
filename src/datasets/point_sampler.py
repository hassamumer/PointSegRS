"""
Sparse point annotation generation from full segmentation masks.

Samples K labeled pixels per class, where K is proportional to the
class pixel count and a configurable ratio.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def generate_point_mask(
    full_mask: np.ndarray,
    point_ratio: float = 0.001,
    min_points_per_class: int = 1,
    ignore_index: int = 255,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Convert a full semantic mask into a sparse point-supervision mask.

    For each class present in the image, randomly sample
    max(min_points_per_class, int(ratio * class_pixel_count)) pixels.

    Args:
        full_mask: (H, W) int array with class ids in [0, num_classes-1].
        point_ratio: Fraction of class pixels to label (e.g. 0.001 = 0.1%).
        min_points_per_class: Minimum samples per class if class exists.
        ignore_index: Value for unlabeled pixels.
        rng: NumPy random generator for reproducibility.

    Returns:
        point_mask: (H, W) same shape; labeled pixels keep class id,
                    unlabeled pixels = ignore_index.
    """
    rng = rng or np.random.default_rng()
    full_mask = full_mask.astype(np.int64)
    h, w = full_mask.shape
    point_mask = np.full((h, w), ignore_index, dtype=np.int64)

    classes = np.unique(full_mask)
    classes = classes[classes != ignore_index]

    for cls in classes:
        ys, xs = np.where(full_mask == cls)
        n_class = len(ys)
        if n_class == 0:
            continue

        k = max(min_points_per_class, int(np.ceil(point_ratio * n_class)))
        k = min(k, n_class)

        indices = rng.choice(n_class, size=k, replace=False)
        point_mask[ys[indices], xs[indices]] = cls

    return point_mask


def count_labeled_ratio(point_mask: np.ndarray, ignore_index: int = 255) -> float:
    """Fraction of pixels that are labeled."""
    total = point_mask.size
    labeled = np.sum(point_mask != ignore_index)
    return labeled / max(total, 1)


def point_mask_to_supervision_mask(
    point_mask: np.ndarray,
    ignore_index: int = 255,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns (targets, binary_mask) for loss computation.

    targets: same as point_mask (ignore_index on unlabeled).
    binary_mask: 1 where labeled, 0 elsewhere.
    """
    binary_mask = (point_mask != ignore_index).astype(np.float32)
    return point_mask, binary_mask
