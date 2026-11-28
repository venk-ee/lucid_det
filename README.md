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
./train.sh rtmdet --arch s --epochs 100 --batch-size 16
```

For `coco8` smoke tests, weight conversion (`tools/convert_weights.py`), and inference (`tools/infer.py`), see [docs/quickstart.md](docs/quickstart.md).
