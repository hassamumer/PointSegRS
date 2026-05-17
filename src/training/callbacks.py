"""Training callbacks: early stopping and checkpoint management."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import torch


class EarlyStopping:
    """Stop training when monitored metric stops improving."""

    def __init__(
        self,
        patience: int = 10,
        monitor: str = "val_miou",
        mode: str = "max",
        min_delta: float = 0.0,
    ) -> None:
        self.patience = patience
        self.monitor = monitor
        self.mode = mode
        self.min_delta = min_delta
        self.counter = 0
        self.best_score: Optional[float] = None
        self.should_stop = False

    def step(self, metrics: Dict[str, float]) -> bool:
        """Update state; return True if training should stop."""
        score = metrics.get(self.monitor)
        if score is None:
            return False

        if self.best_score is None:
            self.best_score = score
            return False

        improved = (
            score > self.best_score + self.min_delta
            if self.mode == "max"
            else score < self.best_score - self.min_delta
        )

        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
                return True
        return False


class CheckpointManager:
    """Save and load model checkpoints."""

    def __init__(self, checkpoint_dir: Path, save_best: bool = True) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.save_best = save_best
        self.best_score: Optional[float] = None

    def save(
        self,
        state: Dict[str, Any],
        filename: str = "last.pt",
        is_best: bool = False,
    ) -> Path:
        path = self.checkpoint_dir / filename
        torch.save(state, path)
        if is_best and self.save_best:
            best_path = self.checkpoint_dir / "best.pt"
            torch.save(state, best_path)
        return path

    def load(self, path: Path, device: str = "cpu") -> Dict[str, Any]:
        return torch.load(path, map_location=device, weights_only=False)
