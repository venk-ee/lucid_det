# LucidDet

LucidDet is a pure-PyTorch reimplementation of RTMDet, YOLOX, NanoDet-Plus, and YOLOv1 — no MMCV or MMEngine — for students and researchers who want to read, modify, and train object detectors.

[![CI](https://github.com/venk-ee/lucid_det/actions/workflows/ci.yml/badge.svg)](https://github.com/venk-ee/lucid_det/actions/workflows/ci.yml)
[![CodeRabbit Reviews](https://img.shields.io/coderabbit/prs/github/venk-ee/lucid_det?label=Reviewed%20by%20CodeRabbit&logo=coderabbit)](https://coderabbit.ai)
[![Dependabot](https://img.shields.io/badge/Dependabot-active-025E8C?logo=dependabot&logoColor=white)](https://github.com/venk-ee/lucid_det/security/dependabot)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

![RTMDet-tiny training on coco8 — 12 epochs](docs/assets/luciddet_training.gif)

*Real fine-tune on `coco8` (4 val images, smoke test), sped up — best val AP 0.657, `best.pth` saved. Command in [Train guide](docs/modes/train.md).*

## Benchmarks

| Model | Input | COCO AP | Params | Pretrained weights |
| :--- | :--- | :--- | :--- | :--- |
| RTMDet-tiny | 640×640 | 41.1† (40.9‡) | 4.90M | [HF](https://huggingface.co/venk-0/luciddet-weights/tree/main/rtmdet_tiny) |
| RTMDet-s | 640×640 | 44.6† | 8.89M | [HF](https://huggingface.co/venk-0/luciddet-weights/tree/main/rtmdet_s) |
| RTMDet-m | 640×640 | 49.3† | 24.71M | [HF](https://huggingface.co/venk-0/luciddet-weights/tree/main/rtmdet_m) |
| RTMDet-l | 640×640 | 51.4† | 52.32M | [HF](https://huggingface.co/venk-0/luciddet-weights/tree/main/rtmdet_l) |

† Official checkpoint AP — our weights are conversions of it. Params are LucidDet counts.
‡ Measured by us (earlier fix version): 40.9 AP on full COCO val2017; both versions measured 44.56 AP on a 300-image subset. Full re-run pending.

YOLOX, NanoDet-Plus, and YOLOv1: [Models](docs/models/README.md).

## Quick Start

Train RTMDet-tiny on COCO 2017 (expects `train2017/`, `val2017/`, `annotations/` under `data/` — nothing is downloaded for you):

```bash
git clone https://github.com/venk-ee/lucid_det.git
cd lucid_det
uv sync
./train.sh rtmdet --arch tiny --epochs 100
```

The bundled `coco8` dataset is only for smoke-testing — see [docs/quickstart.md](docs/quickstart.md). Checkpoints are saved under `work_dirs/`.

Or run a pretrained model — download the weights, then inference:

```bash
mkdir -p checkpoints outputs
curl -L https://huggingface.co/venk-0/luciddet-weights/resolve/main/rtmdet_tiny/rtmdet_tiny.safetensors -o checkpoints/rtmdet_tiny.safetensors
./train.sh python tools/infer.py \
  --img path/to/image.jpg \
  --weights checkpoints/rtmdet_tiny.safetensors \
  --out outputs/pred.jpg \
  --thr 0.3
```

Training, smoke tests, and custom datasets: see [docs/quickstart.md](docs/quickstart.md). Pretrained weights (.safetensors/.pth/.onnx) for RTMDet (tiny–l), YOLOX (tiny–x), and NanoDet-Plus-m-416: [venk-0/luciddet-weights](https://huggingface.co/venk-0/luciddet-weights). No YOLOv1 weights are hosted in that repo; convert your own with [Weights](docs/guides/weights.md).

## Supported Architectures

| Family | Backbone | Neck | Head | Assigner | Primary Losses |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **RTMDet** | `CSPNeXt` | `CSPNeXtPAFPN` | `SepBNHead` | `SimOTA` | `QualityFocalLoss` + `CIoULoss` / `GIoULoss` |
| **YOLOX** | `CSPDarknet` | `YOLOXPAFPN` | `YOLOXHead` | `SimOTA` | `QualityFocalLoss` / `BCEWithLogitsLoss` + `CIoULoss` / `IoULoss` |
| **NanoDet-Plus** | `ShuffleNetV2` | `GhostPAN` | `NanoDetPlusHead` | `SimOTA` (+ training-only AGM aux loss) | `QualityFocalLoss` + `GIoULoss` + `DistributionFocalLoss` |
| **YOLOv1** | `Darknet24` | `IdentityNeck` | `YOLOv1Head` | Dense grid | `YOLOv1Loss` (MSE) |

## Documentation

| Section | Description | Link |
| :--- | :--- | :--- |
| **Docs Hub** | Full documentation index | [docs/README.md](docs/README.md) |
| **Quickstart** | Install, sanity check, `coco8` smoke train, inference | [docs/quickstart.md](docs/quickstart.md) |
| **Models** | Family pages, variants, Python & CLI usage | [docs/models/README.md](docs/models/README.md) |
| **Modes** | Train, Val, and Predict guides | [Train](docs/modes/train.md) · [Val](docs/modes/val.md) · [Predict](docs/modes/predict.md) |
| **Datasets** | COCO JSON format & built-in `coco8` | [docs/datasets/README.md](docs/datasets/README.md) · [COCO8](docs/datasets/coco8.md) |
| **Guides** | Weight conversion, custom components, RTMDet AP parity & Kaggle benchmark | [Weights](docs/guides/weights.md) · [Custom Components](docs/guides/custom_components.md) · [RTMDet AP Parity](docs/guides/rtmdet_ap_parity.md) · [Kaggle Benchmark](docs/guides/kaggle_benchmark.md) |
| **API Reference** | Module and symbol map | [docs/reference/README.md](docs/reference/README.md) |
