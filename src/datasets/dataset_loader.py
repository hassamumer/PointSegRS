"""
Remote sensing segmentation datasets with sparse point supervision.

Primary dataset: LoveDA (https://github.com/Junjue-Wang/LoveDA)
Urban + Rural semantic segmentation, 7 classes.
"""

from __future__ import annotations

import json
import os
import shutil
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
from urllib.request import urlretrieve

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, random_split
from tqdm import tqdm

from .point_sampler import generate_point_mask
from .transforms import get_train_transforms, get_val_transforms

# LoveDA class names
LOVEDA_CLASSES = [
    "background",
    "building",
    "road",
    "water",
    "barren",
    "forest",
    "agricultural",
]

LOVEDA_DOWNLOAD_URL = (
    "https://zenodo.org/record/5706578/files/LoveDA.zip?download=1"
)


def download_loveda(root_dir: Union[str, Path]) -> Path:
    """
    Download and extract LoveDA dataset to root_dir.

    If manual setup is preferred, place extracted LoveDA under:
        root_dir/Train/Urban|Rural/images_png, masks_png
        root_dir/Val/...
    """
    root = Path(root_dir)
    root.mkdir(parents=True, exist_ok=True)

    marker = root / ".download_complete"
    if marker.exists():
        return root

    zip_path = root.parent / "LoveDA.zip"
    if not zip_path.exists():
        print(f"Downloading LoveDA to {zip_path} (this may take a while)...")
        try:
            urlretrieve(LOVEDA_DOWNLOAD_URL, zip_path)
        except Exception as e:
            raise RuntimeError(
                "Automatic download failed. Please download LoveDA manually from "
                "https://github.com/Junjue-Wang/LoveDA and extract to "
                f"{root}. Original error: {e}"
            ) from e

    print("Extracting LoveDA...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(root.parent)

    # Zenodo extract may create LoveDA/ subfolder
    extracted = root.parent / "LoveDA"
    if extracted.exists() and not (root / "Train").exists():
        for item in extracted.iterdir():
            dest = root / item.name
            if dest.exists():
                continue
            shutil.move(str(item), str(dest))

    marker.touch()
    print(f"LoveDA ready at {root}")
    return root


def _collect_loveda_pairs(split_dir: Path) -> List[Tuple[Path, Path]]:
    """Collect (image, mask) paths from LoveDA split folder."""
    pairs: List[Tuple[Path, Path]] = []
    for domain in ("Urban", "Rural"):
        img_dir = split_dir / domain / "images_png"
        mask_dir = split_dir / domain / "masks_png"
        if not img_dir.exists():
            continue
        for img_path in sorted(img_dir.glob("*.png")):
            mask_path = mask_dir / img_path.name
            if mask_path.exists():
                pairs.append((img_path, mask_path))
    return pairs


class LoveDADataset(Dataset):
    """
    LoveDA dataset with on-the-fly sparse point label generation.

    Returns dict with:
        image, point_mask (for training loss), mask (full GT for eval)
    """

    def __init__(
        self,
        root_dir: Union[str, Path],
        split: str = "train",
        image_size: Tuple[int, int] = (512, 512),
        point_ratio: float = 0.001,
        min_points_per_class: int = 1,
        ignore_index: int = 255,
        transform: Optional[Callable] = None,
        seed: int = 42,
        download: bool = True,
        sample_list: Optional[List[Tuple[Path, Path]]] = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.split = split
        self.image_size = image_size
        self.point_ratio = point_ratio
        self.min_points_per_class = min_points_per_class
        self.ignore_index = ignore_index
        self.transform = transform
        self.rng = np.random.default_rng(seed + hash(split) % 10000)

        if download:
            download_loveda(self.root_dir)

        if sample_list is not None:
            self.samples = sample_list
        else:
            split_name = "Train" if split == "train" else "Val"
            split_dir = self.root_dir / split_name
            if not split_dir.exists():
                raise FileNotFoundError(
                    f"LoveDA split not found: {split_dir}. "
                    "Run download or place data manually."
                )
            self.samples = _collect_loveda_pairs(split_dir)

        if len(self.samples) == 0:
            raise RuntimeError(f"No samples found for split={split} in {self.root_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        img_path, mask_path = self.samples[idx]
        image = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        # LoveDA masks use 1-7; remap to 0-6
        mask = mask.astype(np.int64)
        mask = np.clip(mask - 1, 0, 6)

        point_mask = generate_point_mask(
            mask,
            point_ratio=self.point_ratio,
            min_points_per_class=self.min_points_per_class,
            ignore_index=self.ignore_index,
            rng=self.rng,
        )

        if self.transform:
            transformed = self.transform(
                image=image,
                mask=mask,
                point_mask=point_mask,
            )
            image = transformed["image"]
            mask = transformed["mask"].long()
            point_mask = transformed["point_mask"].long()
        else:
            image = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
            mask = torch.from_numpy(mask).long()
            point_mask = torch.from_numpy(point_mask).long()

        return {
            "image": image,
            "point_mask": point_mask,
            "mask": mask,
            "image_path": str(img_path),
        }


def build_dataloaders(
    config: Dict[str, Any],
    project_root: Optional[Path] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Build train, val, and test dataloaders from config."""
    project_root = project_root or Path.cwd()
    data_cfg = config["data"]
    root = project_root / data_cfg["root_dir"]

    image_size = tuple(data_cfg["image_size"])
    aug_cfg = config.get("augmentation", {}).get("train", {})

    # Collect all train samples then split
    full_train = LoveDADataset(
        root_dir=root,
        split="train",
        image_size=image_size,
        point_ratio=data_cfg["point_ratio"],
        min_points_per_class=data_cfg.get("min_points_per_class", 1),
        ignore_index=data_cfg["ignore_index"],
        transform=None,
        seed=config["project"]["seed"],
        download=data_cfg.get("download", True),
    )

    n = len(full_train.samples)
    val_ratio = data_cfg.get("val_split", 0.15)
    test_ratio = data_cfg.get("test_split", 0.15)
    n_val = int(n * val_ratio)
    n_test = int(n * test_ratio)
    n_train = n - n_val - n_test

    indices = torch.randperm(n, generator=torch.Generator().manual_seed(config["project"]["seed"]))
    train_idx = indices[:n_train].tolist()
    val_idx = indices[n_train : n_train + n_val].tolist()
    test_idx = indices[n_train + n_val :].tolist()

    train_samples = [full_train.samples[i] for i in train_idx]
    val_samples = [full_train.samples[i] for i in val_idx]
    test_samples = [full_train.samples[i] for i in test_idx]

    max_train = data_cfg.get("max_train_samples")
    max_val = data_cfg.get("max_val_samples")
    if max_train:
        train_samples = train_samples[:max_train]
    if max_val:
        val_samples = val_samples[:max_val]

    train_ds = LoveDADataset(
        root_dir=root,
        split="train",
        image_size=image_size,
        point_ratio=data_cfg["point_ratio"],
        min_points_per_class=data_cfg.get("min_points_per_class", 1),
        ignore_index=data_cfg["ignore_index"],
        transform=get_train_transforms(image_size, aug_cfg),
        seed=config["project"]["seed"],
        download=False,
        sample_list=train_samples,
    )
    val_ds = LoveDADataset(
        root_dir=root,
        split="train",
        image_size=image_size,
        point_ratio=data_cfg["point_ratio"],
        min_points_per_class=data_cfg.get("min_points_per_class", 1),
        ignore_index=data_cfg["ignore_index"],
        transform=get_val_transforms(image_size),
        seed=config["project"]["seed"] + 1,
        download=False,
        sample_list=val_samples,
    )
    test_ds = LoveDADataset(
        root_dir=root,
        split="train",
        image_size=image_size,
        point_ratio=data_cfg["point_ratio"],
        min_points_per_class=data_cfg.get("min_points_per_class", 1),
        ignore_index=data_cfg["ignore_index"],
        transform=get_val_transforms(image_size),
        seed=config["project"]["seed"] + 2,
        download=False,
        sample_list=test_samples,
    )

    train_cfg = config["training"]
    eval_cfg = config.get("evaluation", {})

    train_loader = DataLoader(
        train_ds,
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        num_workers=train_cfg.get("num_workers", 4),
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=train_cfg["batch_size"],
        shuffle=False,
        num_workers=train_cfg.get("num_workers", 4),
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=eval_cfg.get("batch_size", 4),
        shuffle=False,
        num_workers=eval_cfg.get("num_workers", 2),
        pin_memory=True,
    )

    return train_loader, val_loader, test_loader


def save_point_label_visualization(
    dataset: LoveDADataset,
    output_dir: Path,
    num_samples: int = 5,
) -> None:
    """Save point supervision visualization images."""
    from ..utils.visualization import plot_point_supervision

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for i in range(min(num_samples, len(dataset))):
        sample = dataset[i]
        img = sample["image"].numpy()
        mask = sample["mask"].numpy()
        point = sample["point_mask"].numpy()
        plot_point_supervision(
            img,
            mask,
            point,
            save_path=output_dir / f"point_sample_{i}.png",
            title=f"ratio={dataset.point_ratio}",
        )


def get_dataset_info(config: Dict[str, Any]) -> Dict[str, Any]:
    """Return dataset metadata for reporting."""
    return {
        "name": config["data"].get("dataset", "loveda"),
        "num_classes": config["data"]["num_classes"],
        "classes": LOVEDA_CLASSES,
        "image_size": config["data"]["image_size"],
        "point_ratio": config["data"]["point_ratio"],
    }
