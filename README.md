# LucidDet

LucidDet is a clean, modular, pure-PyTorch reimplementation of MMDetection-proven detectors (RTMDet, YOLOX, NanoDet-Plus, and YOLOv1) for students and researchers who want to read, modify, and train object detectors without MMCV or MMEngine.

[![CI](https://github.com/venk-ee/lucid_det/actions/workflows/ci.yml/badge.svg)](https://github.com/venk-ee/lucid_det/actions/workflows/ci.yml)
[![CodeRabbit Reviews](https://img.shields.io/coderabbit/prs/github/venk-ee/lucid_det?label=Reviewed%20by%20CodeRabbit&logo=coderabbit)](https://coderabbit.ai)
[![Dependabot](https://img.shields.io/badge/Dependabot-active-025E8C?logo=dependabot&logoColor=white)](https://github.com/venk-ee/lucid_det/security/dependabot)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

![RTMDet-tiny predictions (bus and people) on the Ultralytics demo image](docs/assets/rtmdet_tiny_prediction.jpg)

![LucidDet quickstart: terminal recording of downloading weights and running inference](docs/assets/luciddet_quickstart.gif)

*Terminal recording rendered from a real PTY session at ~3× (setup pre-done) — downloads the weights and runs inference on a COCO8 image, then shows the produced image. Exact commands in [Quick Start](#quick-start) below. Hero image: RTMDet-tiny on Ultralytics' demo `bus.jpg`.*

## Benchmarks

| Model | Input | COCO AP | Params | Pretrained weights |
| :--- | :--- | :--- | :--- | :--- |
| RTMDet-tiny | 640×640 | 41.1† (40.9‡) | 4.90M | [HF](https://huggingface.co/venk-0/luciddet-weights/tree/main/rtmdet_tiny) |
| RTMDet-s | 640×640 | 44.6† | 8.89M | [HF](https://huggingface.co/venk-0/luciddet-weights/tree/main/rtmdet_s) |
| RTMDet-m | 640×640 | 49.3† | 24.71M | [HF](https://huggingface.co/venk-0/luciddet-weights/tree/main/rtmdet_m) |
| RTMDet-l | 640×640 | 51.4† | 52.32M | [HF](https://huggingface.co/venk-0/luciddet-weights/tree/main/rtmdet_l) |

† Upstream-published COCO val2017 AP (AP50:95, no TTA) for the original OpenMMLab MMYOLO checkpoint; LucidDet weights are strict-load conversions of it. Params counted in LucidDet (num_classes=80).
‡ LucidDet-measured: 40.9 AP (0.40883) on the full 5,000-image COCO val2017, measured in a run of a slightly earlier iteration of the parity fix in [PR #21](https://github.com/venk-ee/lucid_det/pull/21); the final simplified code was verified identical on a 300-image subset (AP 0.4456). Full-val re-run with final code pending.

YOLOX and NanoDet-Plus variants, architectures, and training: see [Models](docs/models/README.md).

## Quick Start

```bash
git clone https://github.com/venk-ee/lucid_det.git
cd lucid_det
uv sync
mkdir -p checkpoints outputs
curl -L https://huggingface.co/venk-0/luciddet-weights/resolve/main/rtmdet_tiny/rtmdet_tiny.safetensors -o checkpoints/rtmdet_tiny.safetensors
./train.sh python tools/infer.py \
  --img data/coco8/images/val/000000000036.jpg \
  --weights checkpoints/rtmdet_tiny.safetensors \
  --out outputs/pred_rtmdet_tiny.jpg \
  --thr 0.3
```

Training, smoke tests, and custom datasets: see [docs/quickstart.md](docs/quickstart.md). Pretrained weights (.safetensors/.pth/.onnx) for all families: [venk-0/luciddet-weights](https://huggingface.co/venk-0/luciddet-weights).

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
