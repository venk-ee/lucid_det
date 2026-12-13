# LucidDet Docs

Pure PyTorch object detection without OpenMMLab or MMCV dependencies.

## Navigation

| Section | What's inside | Link |
| :--- | :--- | :--- |
| **Getting Started** | Install with `uv`, sanity check, `coco8` smoke train, inference | [Quickstart](quickstart.md) |
| **Models** | Model family overview, variants, Python & CLI usage | [Models Overview](models/README.md) |
| **Modes** | Training loop, validation/COCO AP, CLI & Python inference | [Train](modes/train.md) · [Val](modes/val.md) · [Predict](modes/predict.md) |
| **Datasets** | COCO JSON layout, `xyxy` box convention, built-in `coco8` | [Datasets](datasets/README.md) · [COCO8](datasets/coco8.md) |
| **Guides** | Official weight conversion, custom modules, RTMDet AP parity, and the Kaggle CLI benchmark | [Weights](guides/weights.md) · [Custom Components](guides/custom_components.md) · [RTMDet AP Parity](guides/rtmdet_ap_parity.md) · [Kaggle Benchmark](guides/kaggle_benchmark.md) |
| **Reference** | Package-by-package module and symbol map | [API Reference](reference/README.md) |

## Model Docs

- [RTMDet](models/rtmdet.md): `CSPNeXt` + `CSPNeXtPAFPN` + `SepBNHead`
- [YOLOX](models/yolox.md): `CSPDarknet` + `YOLOXPAFPN` + `YOLOXHead`
- [NanoDet-Plus](models/nanodet_plus.md): `ShuffleNetV2` + `GhostPAN` + `NanoDetPlusHead` (+ training-only AGM)
- [YOLOv1](models/yolov1.md): `Darknet24` + `YOLOv1Head`
