"""
Partial Cross Entropy Loss for weakly supervised segmentation.

Computes cross-entropy only on labeled pixels; unlabeled pixels (ignore_index)
are excluded from the loss via a binary mask.

    Loss = sum(CE(pred_i, y_i) * mask_i) / sum(mask_i)

where mask_i = 1 if pixel i is labeled, else 0.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class PartialCrossEntropyLoss(nn.Module):
    """
    Partial Cross Entropy for point-supervised segmentation.

    Args:
        ignore_index: Label value for unlabeled pixels (default 255).
        reduction: 'mean' (labeled pixels only) or 'sum'.
        class_weights: Optional per-class weights tensor (C,).
    """

    def __init__(
        self,
        ignore_index: int = 255,
        reduction: str = "mean",
        class_weights: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        if reduction not in ("mean", "sum"):
            raise ValueError(f"reduction must be 'mean' or 'sum', got {reduction}")
        self.ignore_index = ignore_index
        self.reduction = reduction
        self.register_buffer("class_weights", class_weights)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            logits: (N, C, H, W) raw model output.
            targets: (N, H, W) int64 labels; unlabeled = ignore_index.

        Returns:
            Scalar loss averaged over labeled pixels.
        """
        n, c, h, w = logits.shape
        # Per-pixel CE without reduction: (N, H, W)
        ce = F.cross_entropy(
            logits,
            targets,
            weight=self.class_weights,
            ignore_index=self.ignore_index,
            reduction="none",
        )

        # mask_i = 1 for labeled pixels
        labeled_mask = (targets != self.ignore_index).float()

        weighted_ce = ce * labeled_mask
        num_labeled = labeled_mask.sum()

        if num_labeled == 0:
            # No labeled pixels in batch — return zero loss connected to graph
            return logits.sum() * 0.0

        if self.reduction == "mean":
            return weighted_ce.sum() / num_labeled
        return weighted_ce.sum()


def partial_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = 255,
) -> torch.Tensor:
    """Functional API for Partial CE (unit-test friendly)."""
    loss_fn = PartialCrossEntropyLoss(ignore_index=ignore_index)
    return loss_fn(logits, targets)
