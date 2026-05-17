#!/usr/bin/env python3
"""
Train weakly supervised segmentation model with Partial CE Loss.

Usage:
    python train.py
    python train.py --config src/configs/config.yaml
    python train.py --point-ratio 0.0001 --model unet
    python train.py --run-experiments  # run all point-ratio x model experiments
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import build_dataloaders
from src.training import Trainer
from src.utils import plot_training_curves, set_seed
from src.utils.logger import get_logger


def load_config(config_path: Path) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train point-supervised segmentation")
    parser.add_argument(
        "--config",
        type=str,
        default="src/configs/config.yaml",
        help="Path to config YAML",
    )
    parser.add_argument("--point-ratio", type=float, default=None)
    parser.add_argument("--model", type=str, default=None, choices=["unet", "deeplabv3plus"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--run-experiments",
        action="store_true",
        help="Run Experiment 1 (ratios) and Experiment 2 (architectures)",
    )
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def apply_overrides(config: dict, args: argparse.Namespace) -> dict:
    cfg = copy.deepcopy(config)
    if args.point_ratio is not None:
        cfg["data"]["point_ratio"] = args.point_ratio
    if args.model is not None:
        cfg["model"]["name"] = args.model
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["training"]["batch_size"] = args.batch_size
    if args.device is not None:
        cfg["project"]["device"] = args.device
    if args.seed is not None:
        cfg["project"]["seed"] = args.seed
    return cfg


def train_single(config: dict, logger) -> dict:
    set_seed(config["project"]["seed"])
    train_loader, val_loader, _ = build_dataloaders(config, PROJECT_ROOT)
    trainer = Trainer(config, train_loader, val_loader, PROJECT_ROOT)
    result = trainer.train()

    fig_path = PROJECT_ROOT / "reports" / "figures" / f"curves_{trainer._experiment_name()}.png"
    plot_training_curves(
        trainer.history,
        fig_path,
        metrics=["train_loss", "val_loss", "val_miou", "val_pixel_acc"],
    )
    logger.info(f"Training curves saved to {fig_path}")
    return result


def run_experiments(base_config: dict, logger) -> dict:
    """Experiment 1: point ratios. Experiment 2: architectures."""
    results = {}
    exp_cfg = base_config.get("experiments", {})
    ratios = exp_cfg.get("point_ratios", [0.0001, 0.0005, 0.001, 0.01])
    models = exp_cfg.get("models", ["unet", "deeplabv3plus"])

    for model_name in models:
        for ratio in ratios:
            cfg = copy.deepcopy(base_config)
            cfg["model"]["name"] = model_name
            cfg["data"]["point_ratio"] = ratio
            key = f"{model_name}_ratio_{ratio}"
            logger.info(f"=== Experiment: {key} ===")
            try:
                result = train_single(cfg, logger)
                results[key] = {
                    "best_miou": result["best_miou"],
                    "checkpoint_dir": result["checkpoint_dir"],
                }
            except Exception as e:
                logger.error(f"Experiment {key} failed: {e}")
                results[key] = {"error": str(e)}

    out_path = PROJECT_ROOT / "reports" / "experiment_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"All experiment results saved to {out_path}")
    return results


def main() -> None:
    args = parse_args()
    config_path = PROJECT_ROOT / args.config
    base_config = load_config(config_path)
    config = apply_overrides(base_config, args)

    logger = get_logger("train", log_file=PROJECT_ROOT / "logs" / "train.log")
    logger.info(f"Project root: {PROJECT_ROOT}")

    if args.run_experiments:
        run_experiments(config, logger)
    else:
        train_single(config, logger)


if __name__ == "__main__":
    main()
