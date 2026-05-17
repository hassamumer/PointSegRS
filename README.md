# Weakly Supervised Remote Sensing Segmentation

Production-quality research codebase for **point-supervised semantic segmentation** of remote sensing imagery using **Partial Cross Entropy Loss**.

Train segmentation models (U-Net, DeepLabV3+) on the [LoveDA](https://github.com/Junjue-Wang/LoveDA) dataset with sparse point labels instead of full pixel-wise masks.

---

## Project Overview

| Component | Description |
|-----------|-------------|
| **Supervision** | Random point samples per class (0.01%–1% of class pixels) |
| **Loss** | Partial CE — cross-entropy only on labeled pixels (`ignore_index=255`) |
| **Dataset** | LoveDA (Urban + Rural, 7 classes) |
| **Models** | U-Net, DeepLabV3+ (ResNet-34 encoder) |
| **Metrics** | mIoU, Pixel Accuracy, Dice, F1 |

```
RGB Image  +  Full Mask  -->  Point Sampler  -->  Sparse Labels
                                                      |
                                              Partial CE Loss
                                                      |
                                                 Segmentation Model
```

---

## Folder Structure

```
weakly_supervised_segmentation/
├── data/
│   ├── raw/              # LoveDA download / manual placement
│   ├── processed/
│   └── point_labels/
├── notebooks/
│   ├── dataset_visualization.ipynb
│   ├── training_experiments.ipynb
│   └── evaluation.ipynb
├── src/
│   ├── datasets/         # Loader, transforms, point sampling
│   ├── models/           # U-Net, DeepLabV3+
│   ├── losses/           # Partial CE
│   ├── training/         # Trainer, metrics, callbacks
│   ├── utils/            # Viz, logging, seed
│   └── configs/config.yaml
├── reports/
│   ├── figures/
│   └── technical_report.md
├── tests/
├── train.py
├── evaluate.py
└── requirements.txt
```

---

## Installation

```bash
cd weakly_supervised_segmentation
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt
```

**Requirements:** Python 3.10+, CUDA-capable GPU recommended.

---

## Dataset Setup

### Automatic (recommended)

On first `python train.py`, LoveDA is downloaded from Zenodo and extracted to `data/raw/loveda/`.

### Manual

1. Download [LoveDA](https://github.com/Junjue-Wang/LoveDA)
2. Extract so the structure is:

```
data/raw/loveda/
├── Train/
│   ├── Urban/
│   │   ├── images_png/
│   │   └── masks_png/
│   └── Rural/
│       ├── images_png/
│       └── masks_png/
└── Val/
    └── ...
```

3. Set `data.download: false` in `src/configs/config.yaml` if already present.

---

## Training

### Single run (default config)

```bash
python train.py
```

### Custom settings

```bash
python train.py --model deeplabv3plus --point-ratio 0.001 --epochs 50 --device cuda
```

### Full experiment suite

Runs all combinations of point ratios × architectures:

```bash
python train.py --run-experiments
```

Results: `reports/experiment_results.json`, checkpoints under `checkpoints/`, TensorBoard logs under `logs/`.

### Quick debug run

Edit `src/configs/config.yaml`:

```yaml
data:
  max_train_samples: 100
  max_val_samples: 30
training:
  epochs: 5
```

---

## Evaluation

```bash
# Evaluate best checkpoint for current config
python evaluate.py

# Specific checkpoint
python evaluate.py --checkpoint checkpoints/unet_ratio_0.001/best.pt

# All trained experiments
python evaluate.py --run-all-experiments
```

Outputs:

- `reports/evaluation_results.json`
- `reports/figures/predictions/` — visualization samples
- `reports/figures/miou_comparison.png`

---

## Configuration

Edit `src/configs/config.yaml`:

| Key | Description |
|-----|-------------|
| `data.point_ratio` | Fraction of class pixels to label (0.0001 = 0.01%) |
| `model.name` | `unet` or `deeplabv3plus` |
| `training.mixed_precision` | AMP training |
| `experiments.point_ratios` | Grid for `--run-experiments` |

---

## Partial Cross Entropy Loss

```python
from src.losses import PartialCrossEntropyLoss

criterion = PartialCrossEntropyLoss(ignore_index=255)
loss = criterion(logits, point_mask)  # point_mask: labeled pixels only
```

Run unit tests:

```bash
python tests/test_partial_ce_loss.py
```

---

## Notebooks

| Notebook | Purpose |
|----------|---------|
| `dataset_visualization.ipynb` | Point label visualization at multiple densities |
| `training_experiments.ipynb` | Interactive experiment runs |
| `evaluation.ipynb` | Results tables and charts |

```bash
jupyter notebook notebooks/
```

---

## Example Outputs

After training and evaluation:

- **Training curves:** `reports/figures/curves_unet_ratio_0.001.png`
- **Point supervision:** `reports/figures/point_visualization/`
- **Predictions:** `reports/figures/predictions/`
- **Technical report:** `reports/technical_report.md`

---

## Results Summary

| Experiment | Setting | Expected trend |
|------------|---------|----------------|
| Exp 1 | Point ratio ↑ | mIoU increases |
| Exp 2 | DeepLabV3+ vs U-Net | DeepLabV3+ slightly higher mIoU |
| Exp 3 (bonus) | Pseudo-labels | Further gain with care |

See `reports/technical_report.md` for methodology, tables, and analysis.

---

## Bonus Features

| Feature | Location |
|---------|----------|
| Pseudo-label refinement | `src/training/pseudo_label.py` |
| TensorBoard logging | `logs/` |
| Early stopping | `src/training/callbacks.py` |

To enable pseudo-labels, extend `Trainer.train_epoch` to call `pseudo_label_loss`.

---

## Reproducibility

```python
from src.utils import set_seed
set_seed(42)
```

Config seed: `project.seed` in `config.yaml`.

---

## Citation

If you use LoveDA, cite:

```bibtex
@inproceedings{wang2021loveda,
  title={LoveDA: A Remote Sensing Land-Cover Dataset for Domain Adaptive Semantic Segmentation},
  author={Wang, Junjue and others},
  booktitle={NeurIPS},
  year={2021}
}
```

---

## License

Research and educational use. LoveDA dataset terms apply to downloaded data.
