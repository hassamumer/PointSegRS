"""Albumentations-based augmentation pipelines."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import albumentations as A
from albumentations.pytorch import ToTensorV2


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_train_transforms(
    image_size: Tuple[int, int] = (512, 512),
    config: Optional[Dict[str, Any]] = None,
) -> A.Compose:
    """Training augmentations applied to image and all masks."""
    config = config or {}
    h, w = image_size

    return A.Compose(
        [
            A.Resize(h, w),
            A.HorizontalFlip(p=config.get("horizontal_flip", 0.5)),
            A.VerticalFlip(p=config.get("vertical_flip", 0.5)),
            A.Rotate(
                limit=config.get("rotate_limit", 15),
                border_mode=0,
                p=0.5,
            ),
            A.RandomBrightnessContrast(
                brightness_limit=config.get("brightness_limit", 0.2),
                contrast_limit=config.get("contrast_limit", 0.2),
                p=0.5,
            ),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ],
        additional_targets={"mask": "mask", "point_mask": "mask"},
    )


def get_val_transforms(image_size: Tuple[int, int] = (512, 512)) -> A.Compose:
    """Validation / test transforms (resize + normalize only)."""
    h, w = image_size
    return A.Compose(
        [
            A.Resize(h, w),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ],
        additional_targets={"mask": "mask", "point_mask": "mask"},
    )
