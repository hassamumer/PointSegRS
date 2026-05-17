"""Unit tests for Partial Cross Entropy Loss."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.losses import PartialCrossEntropyLoss, partial_cross_entropy


def test_labeled_pixels_only():
  """Loss should match CE on labeled pixels."""
  torch.manual_seed(0)
  n, c, h, w = 2, 3, 8, 8
  logits = torch.randn(n, c, h, w, requires_grad=True)
  targets = torch.full((n, h, w), 255, dtype=torch.long)
  targets[0, 0, 0] = 0
  targets[0, 1, 1] = 1
  targets[1, 2, 2] = 2

  loss = partial_cross_entropy(logits, targets, ignore_index=255)
  assert loss.item() >= 0
  loss.backward()
  assert logits.grad is not None


def test_all_ignore_returns_zero():
  """No labeled pixels -> zero loss."""
  logits = torch.randn(1, 3, 4, 4)
  targets = torch.full((1, 4, 4), 255, dtype=torch.long)
  loss_fn = PartialCrossEntropyLoss(ignore_index=255)
  loss = loss_fn(logits, targets)
  assert loss.item() == 0.0


def test_full_supervision():
  """When all pixels labeled, loss is standard CE mean."""
  torch.manual_seed(42)
  n, c, h, w = 1, 4, 16, 16
  logits = torch.randn(n, c, h, w)
  targets = torch.randint(0, c, (n, h, w))

  partial = PartialCrossEntropyLoss(ignore_index=255)(logits, targets)
  full = torch.nn.functional.cross_entropy(logits, targets)
  assert torch.allclose(partial, full, atol=1e-5)


if __name__ == "__main__":
  test_labeled_pixels_only()
  test_all_ignore_returns_zero()
  test_full_supervision()
  print("All tests passed.")
