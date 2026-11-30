# LucidDet

[![CI](https://github.com/venk-ee/lucid_det/actions/workflows/ci.yml/badge.svg)](https://github.com/venk-ee/lucid_det/actions/workflows/ci.yml)
[![CodeRabbit Reviews](https://img.shields.io/coderabbit/prs/github/venk-ee/lucid_det?label=Reviewed%20by%20CodeRabbit&logo=coderabbit)](https://coderabbit.ai)
[![Dependabot](https://img.shields.io/badge/Dependabot-active-025E8C?logo=dependabot&logoColor=white)](https://github.com/venk-ee/lucid_det/security/dependabot)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

Pure PyTorch object detection library with **RTMDet**, **YOLOX**, **NanoDet-Plus**, and **YOLOv1** and zero OpenMMLab or MMCV runtime dependencies.

## Supported Architectures

| Family | Backbone | Neck | Head | Assigner | Primary Losses |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **RTMDet** | `CSPNeXt` | `CSPNeXtPAFPN` | `SepBNHead` | `SimOTA` | `QualityFocalLoss` + `CIoULoss` / `GIoULoss` |
| **YOLOX** | `CSPDarknet` | `YOLOXPAFPN` | `YOLOXHead` | `SimOTA` | `QualityFocalLoss` / `BCEWithLogitsLoss` + `CIoULoss` / `IoULoss` |
| **NanoDet-Plus** | `ShuffleNetV2` | `GhostPAN` | `NanoDetPlusHead` | `SimOTA` / AGM | `QualityFocalLoss` + `GIoULoss` + `DistributionFocalLoss` |
| **YOLOv1** | `Darknet24` | `IdentityNeck` | `YOLOv1Head` | Dense grid | `YOLOv1Loss` (MSE) |

## Documentation

| Section | Description | Link |
| :--- | :--- | :--- |
| **Docs Hub** | Full documentation index | [docs/README.md](docs/README.md) |
| **Quickstart** | Install, sanity check, `coco8` smoke train, inference | [docs/quickstart.md](docs/quickstart.md) |
| **Models** | Family pages, variants, Python & CLI usage | [docs/models/README.md](docs/models/README.md) |
| **Modes** | Train, Val, and Predict guides | [docs/modes/train.md](docs/modes/train.md) |
| **Datasets** | COCO JSON format & built-in `coco8` | [docs/datasets/README.md](docs/datasets/README.md) |
| **Guides** | Weight conversion & custom components | [docs/guides/weights.md](docs/guides/weights.md) |
| **API Reference** | Module and symbol map | [docs/reference/README.md](docs/reference/README.md) |

## Quick Start

```bash
uv sync
./train.sh python tools/sanity.py

# Convert official RTMDet-s / YOLOX-s weights (.pth or .safetensors)
./train.sh python tools/convert_weights.py --preset rtmdet_s --format safetensors

# Run inference
./train.sh python tools/infer.py \
  --img data/coco8/images/val/000000000036.jpg \
  --weights checkpoints/rtmdet_s.safetensors \
  --out outputs/pred_rtmdet.jpg
```

```python
import torch
from models import build_detector

model = build_detector(
    "rtmdet", arch="s", num_classes=80, checkpoint="checkpoints/rtmdet_s.safetensors"
).eval()
with torch.no_grad():
    out = model(torch.randn(1, 3, 640, 640))
```

Pretrained `.safetensors` checkpoints are also available on Hugging Face at [`venk-0/luciddet-weights`](https://huggingface.co/venk-0/luciddet-weights).

For training (`./train.sh rtmdet --arch s --epochs 100 --batch-size 16`), `coco8` smoke tests, and custom datasets, see [docs/quickstart.md](docs/quickstart.md).
