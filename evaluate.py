#!/usr/bin/env python3
"""
Evaluate trained segmentation models on test set.

Usage:
    python evaluate.py --checkpoint checkpoints/unet_ratio_0.001/best.pt
    python evaluate.py --run-all-experiments
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import build_dataloaders
from src.models import build_model
from src.training.metrics import SegmentationMetrics
from src.utils import plot_experiment_comparison, plot_prediction_triplet, set_seed
from src.utils.logger import get_logger
from src.utils.visualization import denormalize_image


def load_config(config_path: Path) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate segmentation model")
    parser.add_argument("--config", type=str, default="src/configs/config.yaml")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--run-all-experiments",
        action="store_true",
        help="Evaluate all checkpoints under checkpoints/",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="reports/evaluation_results.json",
    )
    return parser.parse_args()


@torch.no_grad()
def evaluate_checkpoint(
    checkpoint_path: Path,
    config: dict,
    test_loader: DataLoader,
    device: torch.device,
    save_vis: bool = True,
    vis_dir: Optional[Path] = None,
    num_vis: int = 8,
) -> Dict[str, float]:
    """Load checkpoint and compute test metrics."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if "config" in ckpt:
        config = ckpt["config"]

    model = build_model(config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    num_classes = config["data"]["num_classes"]
    ignore_index = config["data"]["ignore_index"]
    metrics = SegmentationMetrics(num_classes, ignore_index)

    vis_count = 0
    vis_dir = vis_dir or PROJECT_ROOT / "reports" / "figures" / "predictions"
    exp_name = checkpoint_path.parent.name

    for batch in tqdm(test_loader, desc=f"Eval {exp_name}"):
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)
        logits = model(images)
        preds = logits.argmax(dim=1)
        metrics.update(preds, masks)

        if save_vis and vis_count < num_vis:
            for i in range(min(images.size(0), num_vis - vis_count)):
                img_np = images[i].cpu().numpy()
                gt = masks[i].cpu().numpy()
                pred = preds[i].cpu().numpy()
                plot_prediction_triplet(
                    img_np,
                    gt,
                    pred,
                    save_path=vis_dir / f"{exp_name}_sample_{vis_count}.png",
                )
                vis_count += 1

    return metrics.compute()


def find_checkpoints(checkpoint_root: Path) -> List[Path]:
    """Find all best.pt checkpoints."""
    return sorted(checkpoint_root.glob("*/best.pt"))


def main() -> None:
    args = parse_args()
    config = load_config(PROJECT_ROOT / args.config)
    logger = get_logger("evaluate")

    device_str = args.device or config["project"].get("device", "cuda")
    device = torch.device(
        device_str if torch.cuda.is_available() or device_str == "cpu" else "cpu"
    )
    set_seed(config["project"]["seed"])

    _, _, test_loader = build_dataloaders(config, PROJECT_ROOT)
    eval_cfg = config.get("evaluation", {})
    results: Dict[str, dict] = {}

    if args.run_all_experiments:
        ckpt_root = PROJECT_ROOT / config["checkpoint"]["dir"]
        checkpoints = find_checkpoints(ckpt_root)
        if not checkpoints:
            logger.warning("No checkpoints found. Train models first.")
            return
        for ckpt_path in checkpoints:
            name = ckpt_path.parent.name
            logger.info(f"Evaluating {name}")
            metrics = evaluate_checkpoint(
                ckpt_path,
                config,
                test_loader,
                device,
                save_vis=True,
                num_vis=eval_cfg.get("num_vis_samples", 4),
            )
            results[name] = metrics
    elif args.checkpoint:
        ckpt_path = Path(args.checkpoint)
        if not ckpt_path.is_absolute():
            ckpt_path = PROJECT_ROOT / ckpt_path
        metrics = evaluate_checkpoint(
            ckpt_path,
            config,
            test_loader,
            device,
            save_vis=eval_cfg.get("save_predictions", True),
            num_vis=eval_cfg.get("num_vis_samples", 8),
        )
        results[ckpt_path.parent.name] = metrics
    else:
        # Default: try best checkpoint for current config
        exp_name = f"{config['model']['name']}_ratio_{config['data']['point_ratio']}"
        ckpt_path = PROJECT_ROOT / config["checkpoint"]["dir"] / exp_name / "best.pt"
        if not ckpt_path.exists():
            logger.error(f"Checkpoint not found: {ckpt_path}. Specify --checkpoint.")
            sys.exit(1)
        metrics = evaluate_checkpoint(ckpt_path, config, test_loader, device)
        results[exp_name] = metrics

    out_path = PROJECT_ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    serializable = {
        k: {mk: (list(mv) if isinstance(mv, list) else float(mv)) for mk, mv in v.items()}
        for k, v in results.items()
    }
    with open(out_path, "w") as f:
        json.dump(serializable, f, indent=2)
    logger.info(f"Results saved to {out_path}")

    # Comparison chart
    if len(results) > 1:
        miou_map = {k: v.get("miou", 0) for k, v in results.items()}
        plot_experiment_comparison(
            miou_map,
            "miou",
            PROJECT_ROOT / "reports/figures/miou_comparison.png",
        )

    for name, m in results.items():
        logger.info(
            f"{name}: mIoU={m.get('miou', 0):.4f} | "
            f"Acc={m.get('pixel_acc', 0):.4f} | "
            f"Dice={m.get('mean_dice', 0):.4f}"
        )


if __name__ == "__main__":
    main()
