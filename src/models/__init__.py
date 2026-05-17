from __future__ import annotations

from typing import Any, Dict

import torch.nn as nn

from .deeplabv3 import build_deeplabv3plus
from .unet import build_unet


def build_model(config: Dict[str, Any]) -> nn.Module:
    """Factory: select architecture from config['model']['name']."""
    name = config["model"]["name"].lower()
    if name == "unet":
        return build_unet(config)
    if name in ("deeplabv3plus", "deeplabv3", "deeplab"):
        return build_deeplabv3plus(config)
    raise ValueError(f"Unknown model: {name}. Use 'unet' or 'deeplabv3plus'.")


__all__ = ["build_model", "build_unet", "build_deeplabv3plus"]
