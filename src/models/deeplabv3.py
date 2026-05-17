"""DeepLabV3+ segmentation model via segmentation_models_pytorch."""

from __future__ import annotations

from typing import Any, Dict

import segmentation_models_pytorch as smp
import torch.nn as nn


def build_deeplabv3plus(config: Dict[str, Any]) -> nn.Module:
    """
    Build DeepLabV3+ with configurable encoder backbone.

    Args:
        config: Full project config dict.

    Returns:
        Segmentation model outputting (N, C, H, W) logits.
    """
    model_cfg = config["model"]
    data_cfg = config["data"]

    model = smp.DeepLabV3Plus(
        encoder_name=model_cfg.get("encoder", "resnet34"),
        encoder_weights=model_cfg.get("encoder_weights", "imagenet"),
        in_channels=model_cfg.get("in_channels", 3),
        classes=data_cfg["num_classes"],
        activation=None,
    )
    return model
