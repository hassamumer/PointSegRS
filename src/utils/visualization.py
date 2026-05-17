"""Visualization utilities for segmentation and point labels."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import torch

# LoveDA official palette (7 classes)
LOVEDA_COLORS = np.array(
    [
        [255, 255, 255],  # background
        [255, 0, 0],      # building
        [255, 255, 0],    # road
        [0, 0, 255],      # water
        [159, 129, 183],  # barren
        [0, 255, 0],      # forest
        [255, 195, 128],  # agricultural
    ],
    dtype=np.uint8,
)


def mask_to_color(mask: np.ndarray, palette: np.ndarray = LOVEDA_COLORS) -> np.ndarray:
    """Convert integer label mask (H, W) to RGB visualization."""
    mask = mask.astype(np.int64)
    h, w = mask.shape
    color = np.zeros((h, w, 3), dtype=np.uint8)
    for c in range(len(palette)):
        color[mask == c] = palette[c]
    # ignore / unknown
    color[mask == 255] = [128, 128, 128]
    return color


def denormalize_image(
    image: np.ndarray,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> np.ndarray:
    """Undo ImageNet normalization for display."""
    img = image.copy()
    if img.shape[0] == 3:
        img = np.transpose(img, (1, 2, 0))
    for i in range(3):
        img[..., i] = img[..., i] * std[i] + mean[i]
    img = np.clip(img, 0, 1)
    return (img * 255).astype(np.uint8)


def plot_point_supervision(
    image: np.ndarray,
    full_mask: np.ndarray,
    point_mask: np.ndarray,
    save_path: Optional[Union[str, Path]] = None,
    title: str = "Point Supervision",
) -> None:
    """Plot image, full mask, and sparse point labels side by side."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    if image.ndim == 3 and image.shape[0] == 3:
        display_img = denormalize_image(image)
    else:
        display_img = image if image.max() > 1 else (image * 255).astype(np.uint8)

    axes[0].imshow(display_img)
    axes[0].set_title("RGB Image")
    axes[0].axis("off")

    axes[1].imshow(mask_to_color(full_mask))
    axes[1].set_title("Full Mask (GT)")
    axes[1].axis("off")

    point_vis = mask_to_color(point_mask)
    labeled = point_mask != 255
    overlay = display_img.copy()
    overlay[labeled] = (0.6 * overlay[labeled] + 0.4 * point_vis[labeled]).astype(np.uint8)
    axes[2].imshow(overlay)
    axes[2].set_title(f"Sparse Points ({labeled.sum()} labeled px)")
    axes[2].axis("off")

    fig.suptitle(title)
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_prediction_triplet(
    image: np.ndarray,
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    save_path: Optional[Union[str, Path]] = None,
) -> None:
    """Plot image, ground truth, and prediction."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    display_img = denormalize_image(image) if image.shape[0] == 3 else image

    axes[0].imshow(display_img)
    axes[0].set_title("Image")
    axes[0].axis("off")
    axes[1].imshow(mask_to_color(gt_mask))
    axes[1].set_title("Ground Truth")
    axes[1].axis("off")
    axes[2].imshow(mask_to_color(pred_mask))
    axes[2].set_title("Prediction")
    axes[2].axis("off")

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(
    history: dict,
    save_path: Union[str, Path],
    metrics: Optional[List[str]] = None,
) -> None:
    """Plot loss and metric curves from training history."""
    metrics = metrics or ["train_loss", "val_loss", "val_miou", "val_pixel_acc"]
    available = [m for m in metrics if m in history and len(history[m]) > 0]
    if not available:
        return

    n = len(available)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    if n == 1:
        axes = [axes]

    for ax, key in zip(axes, available):
        ax.plot(history[key], label=key)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(key)
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_experiment_comparison(
    results: dict,
    metric: str,
    save_path: Union[str, Path],
    xlabel: str = "Experiment",
) -> None:
    """Bar chart comparing experiments on a single metric."""
    labels = list(results.keys())
    values = [results[k].get(metric, 0) for k in labels]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(labels, values, color="steelblue", edgecolor="black")
    ax.set_ylabel(metric)
    ax.set_xlabel(xlabel)
    ax.set_title(f"Comparison: {metric}")
    plt.xticks(rotation=45, ha="right")
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.3f}",
                ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def tensor_to_numpy(t: torch.Tensor) -> np.ndarray:
    """Move tensor to CPU numpy."""
    return t.detach().cpu().numpy()
