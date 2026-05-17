"""Segmentation evaluation metrics."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch


class SegmentationMetrics:
    """
    Accumulates confusion statistics for mIoU, pixel accuracy, Dice, F1.
    """

    def __init__(
        self,
        num_classes: int,
        ignore_index: int = 255,
    ) -> None:
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.reset()

    def reset(self) -> None:
        self.confusion = np.zeros(
            (self.num_classes, self.num_classes), dtype=np.int64
        )

    def update(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
    ) -> None:
        """
        Args:
            preds: (N, H, W) int predictions.
            targets: (N, H, W) int ground truth (full mask for eval).
        """
        preds = preds.detach().cpu().numpy().astype(np.int64)
        targets = targets.detach().cpu().numpy().astype(np.int64)

        mask = targets != self.ignore_index
        preds = preds[mask]
        targets = targets[mask]

        for t, p in zip(targets.flat, preds.flat):
            if 0 <= t < self.num_classes and 0 <= p < self.num_classes:
                self.confusion[t, p] += 1

    def compute(self) -> Dict[str, float]:
        """Return dict of metrics."""
        return {
            "miou": self._miou(),
            "pixel_acc": self._pixel_accuracy(),
            "mean_dice": self._mean_dice(),
            "mean_f1": self._mean_f1(),
            "per_class_iou": self._per_class_iou(),
        }

    def _per_class_iou(self) -> List[float]:
        ious = []
        for c in range(self.num_classes):
            tp = self.confusion[c, c]
            fn = self.confusion[c, :].sum() - tp
            fp = self.confusion[:, c].sum() - tp
            denom = tp + fn + fp
            ious.append(float(tp / denom) if denom > 0 else 0.0)
        return ious

    def _miou(self) -> float:
        ious = self._per_class_iou()
        valid = [i for i in ious if i > 0 or self.confusion.sum() > 0]
        return float(np.mean(ious)) if ious else 0.0

    def _pixel_accuracy(self) -> float:
        correct = np.trace(self.confusion)
        total = self.confusion.sum()
        return float(correct / total) if total > 0 else 0.0

    def _dice_per_class(self) -> List[float]:
        dice_scores = []
        for c in range(self.num_classes):
            tp = self.confusion[c, c]
            fn = self.confusion[c, :].sum() - tp
            fp = self.confusion[:, c].sum() - tp
            denom = 2 * tp + fp + fn
            dice_scores.append(float(2 * tp / denom) if denom > 0 else 0.0)
        return dice_scores

    def _mean_dice(self) -> float:
        return float(np.mean(self._dice_per_class()))

    def _mean_f1(self) -> float:
        f1_scores = []
        for c in range(self.num_classes):
            tp = self.confusion[c, c]
            fn = self.confusion[c, :].sum() - tp
            fp = self.confusion[:, c].sum() - tp
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (
                2 * precision * recall / (precision + recall)
                if (precision + recall) > 0
                else 0.0
            )
            f1_scores.append(f1)
        return float(np.mean(f1_scores))


def compute_batch_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    ignore_index: int = 255,
) -> Dict[str, float]:
    """One-shot metrics for a single batch."""
    preds = logits.argmax(dim=1)
    m = SegmentationMetrics(num_classes, ignore_index)
    m.update(preds, targets)
    return m.compute()
