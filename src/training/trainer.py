"""
Training loop for weakly supervised segmentation with Partial CE Loss.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from ..losses import PartialCrossEntropyLoss
from ..models import build_model
from ..utils.logger import get_logger
from .callbacks import CheckpointManager, EarlyStopping
from .metrics import SegmentationMetrics


class Trainer:
    """End-to-end trainer for point-supervised semantic segmentation."""

    def __init__(
        self,
        config: Dict[str, Any],
        train_loader: DataLoader,
        val_loader: DataLoader,
        project_root: Path,
    ) -> None:
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.project_root = Path(project_root)

        self.device = self._resolve_device()
        self.model = build_model(config).to(self.device)

        data_cfg = config["data"]
        self.num_classes = data_cfg["num_classes"]
        self.ignore_index = data_cfg["ignore_index"]

        self.criterion = PartialCrossEntropyLoss(
            ignore_index=self.ignore_index
        ).to(self.device)

        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler()
        self.scaler = GradScaler(enabled=config["training"].get("mixed_precision", True))

        ckpt_cfg = config["checkpoint"]
        exp_name = self._experiment_name()
        self.ckpt_dir = self.project_root / ckpt_cfg["dir"] / exp_name
        self.checkpoint_manager = CheckpointManager(
            self.ckpt_dir, save_best=ckpt_cfg.get("save_best", True)
        )

        es_cfg = config["training"].get("early_stopping", {})
        self.early_stopping = (
            EarlyStopping(
                patience=es_cfg.get("patience", 10),
                monitor=es_cfg.get("monitor", "val_miou"),
                mode=es_cfg.get("mode", "max"),
            )
            if es_cfg.get("enabled", True)
            else None
        )

        log_dir = self.project_root / config["logging"]["log_dir"] / exp_name
        self.writer = (
            SummaryWriter(log_dir=str(log_dir))
            if config["logging"].get("tensorboard", True)
            else None
        )

        self.logger = get_logger("trainer", log_file=self.ckpt_dir / "train.log")
        self.history: Dict[str, List[float]] = {
            "train_loss": [],
            "val_loss": [],
            "val_miou": [],
            "val_pixel_acc": [],
            "val_dice": [],
            "val_f1": [],
            "lr": [],
        }

    def _resolve_device(self) -> torch.device:
        dev = self.config["project"].get("device", "cuda")
        if dev == "cuda" and not torch.cuda.is_available():
            get_logger("trainer").warning("CUDA unavailable, using CPU")
            return torch.device("cpu")
        return torch.device(dev if torch.cuda.is_available() or dev == "cpu" else "cpu")

    def _experiment_name(self) -> str:
        m = self.config["model"]["name"]
        r = self.config["data"]["point_ratio"]
        return f"{m}_ratio_{r}"

    def _build_optimizer(self) -> torch.optim.Optimizer:
        cfg = self.config["training"]
        params = self.model.parameters()
        lr = cfg["learning_rate"]
        wd = cfg.get("weight_decay", 1e-4)
        if cfg.get("optimizer", "adamw").lower() == "adam":
            return Adam(params, lr=lr, weight_decay=wd)
        return AdamW(params, lr=lr, weight_decay=wd)

    def _build_scheduler(self):
        cfg = self.config["training"]
        epochs = cfg["epochs"]
        if cfg.get("scheduler") == "cosine":
            return CosineAnnealingLR(self.optimizer, T_max=epochs)
        return ReduceLROnPlateau(self.optimizer, mode="max", patience=3)

    def train_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch} [train]")
        for batch in pbar:
            images = batch["image"].to(self.device)
            point_masks = batch["point_mask"].to(self.device)

            self.optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=self.config["training"].get("mixed_precision", True)):
                logits = self.model(images)
                loss = self.criterion(logits, point_masks)

            self.scaler.scale(loss).backward()

            if clip := self.config["training"].get("gradient_clip"):
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip)

            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += loss.item()
            n_batches += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        return total_loss / max(n_batches, 1)

    @torch.no_grad()
    def validate(self, epoch: int) -> Dict[str, float]:
        self.model.eval()
        metrics = SegmentationMetrics(self.num_classes, self.ignore_index)
        total_loss = 0.0
        n_batches = 0

        for batch in tqdm(self.val_loader, desc=f"Epoch {epoch} [val]"):
            images = batch["image"].to(self.device)
            point_masks = batch["point_mask"].to(self.device)
            full_masks = batch["mask"].to(self.device)

            logits = self.model(images)
            loss = self.criterion(logits, point_masks)
            total_loss += loss.item()
            n_batches += 1

            preds = logits.argmax(dim=1)
            metrics.update(preds, full_masks)

        result = metrics.compute()
        result["val_loss"] = total_loss / max(n_batches, 1)
        return result

    def train(self) -> Dict[str, Any]:
        """Run full training loop."""
        cfg = self.config["training"]
        epochs = cfg["epochs"]
        best_miou = 0.0

        self.logger.info(f"Training on {self.device} | experiment: {self._experiment_name()}")

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            train_loss = self.train_epoch(epoch)
            val_metrics = self.validate(epoch)

            if isinstance(self.scheduler, CosineAnnealingLR):
                self.scheduler.step()
            else:
                self.scheduler.step(val_metrics["miou"])

            lr = self.optimizer.param_groups[0]["lr"]
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_metrics["val_loss"])
            self.history["val_miou"].append(val_metrics["miou"])
            self.history["val_pixel_acc"].append(val_metrics["pixel_acc"])
            self.history["val_dice"].append(val_metrics["mean_dice"])
            self.history["val_f1"].append(val_metrics["mean_f1"])
            self.history["lr"].append(lr)

            if self.writer:
                self.writer.add_scalar("loss/train", train_loss, epoch)
                self.writer.add_scalar("loss/val", val_metrics["val_loss"], epoch)
                self.writer.add_scalar("metrics/miou", val_metrics["miou"], epoch)
                self.writer.add_scalar("metrics/pixel_acc", val_metrics["pixel_acc"], epoch)
                self.writer.add_scalar("lr", lr, epoch)

            is_best = val_metrics["miou"] > best_miou
            if is_best:
                best_miou = val_metrics["miou"]

            state = {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "config": self.config,
                "best_miou": best_miou,
                "val_metrics": val_metrics,
                "history": self.history,
            }
            self.checkpoint_manager.save(state, "last.pt", is_best=is_best)

            elapsed = time.time() - t0
            self.logger.info(
                f"Epoch {epoch}/{epochs} | "
                f"train_loss={train_loss:.4f} | val_loss={val_metrics['val_loss']:.4f} | "
                f"mIoU={val_metrics['miou']:.4f} | time={elapsed:.1f}s"
            )

            if self.early_stopping:
                stop_metrics = {"val_miou": val_metrics["miou"]}
                if self.early_stopping.step(stop_metrics):
                    self.logger.info("Early stopping triggered")
                    break

        # Save history
        history_path = self.ckpt_dir / "history.json"
        with open(history_path, "w") as f:
            json.dump(self.history, f, indent=2)

        if self.writer:
            self.writer.close()

        return {
            "best_miou": best_miou,
            "history": self.history,
            "checkpoint_dir": str(self.ckpt_dir),
        }
