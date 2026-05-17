"""
Optional pseudo-label refinement for semi-supervised learning (bonus).

Generates hard pseudo-labels from model predictions on unlabeled pixels
with confidence thresholding.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F


def generate_pseudo_labels(
    logits: torch.Tensor,
    point_mask: torch.Tensor,
    confidence_threshold: float = 0.9,
    ignore_index: int = 255,
) -> torch.Tensor:
    """
    Refine supervision: keep original point labels, fill unlabeled pixels
    with high-confidence predictions.

    Args:
        logits: (N, C, H, W) model output.
        point_mask: (N, H, W) sparse labels.
        confidence_threshold: Min softmax prob to accept pseudo-label.

    Returns:
        refined_mask: (N, H, W) combined supervision.
    """
    probs = F.softmax(logits, dim=1)
    conf, preds = probs.max(dim=1)

    refined = point_mask.clone()
    unlabeled = point_mask == ignore_index
    confident = (conf >= confidence_threshold) & unlabeled
    refined[confident] = preds[confident]
    return refined


def pseudo_label_loss(
    logits: torch.Tensor,
    point_mask: torch.Tensor,
    criterion,
    confidence_threshold: float = 0.9,
    ignore_index: int = 255,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute Partial CE on refined (point + pseudo) labels."""
    refined = generate_pseudo_labels(
        logits.detach(),
        point_mask,
        confidence_threshold,
        ignore_index,
    )
    return criterion(logits, refined), refined
