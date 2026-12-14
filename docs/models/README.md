# Models

All detectors in `lucid_det` subclass [`SingleStageDetector`](../../models/single_stage.py) (`Backbone -> Neck -> Head`) and accept custom module injection via `backbone=`, `neck=`, and `head=`.

## Supported Families

| Family | Backbone | Neck | Head | Assigner | Primary Losses | Doc |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **RTMDet** | `CSPNeXt` | `CSPNeXtPAFPN` | `SepBNHead` | `SimOTA` | `QualityFocalLoss` + `CIoULoss` / `GIoULoss` | [rtmdet.md](rtmdet.md) |
| **YOLOX** | `CSPDarknet` | `YOLOXPAFPN` | `YOLOXHead` | `SimOTA` | `QualityFocalLoss` / `BCEWithLogitsLoss` + `CIoULoss` / `IoULoss` | [yolox.md](yolox.md) |
| **NanoDet-Plus** | `ShuffleNetV2` | `GhostPAN` | `NanoDetPlusHead` | `SimOTA` (+ training-only AGM aux loss) | `QualityFocalLoss` + `GIoULoss` + `DistributionFocalLoss` | [nanodet_plus.md](nanodet_plus.md) |
| **YOLOv1** | `Darknet24` | `IdentityNeck` | `YOLOv1Head` | Dense grid | `YOLOv1Loss` (MSE) | [yolov1.md](yolov1.md) |

## Building Models in Python

Use [`build_detector`](../../models/__init__.py) or import the model class directly:

```python
from models import build_detector, RTMDet, YOLOX, NanoDetPlus, YOLOv1

model = build_detector("rtmdet", arch="s", num_classes=80)
# or directly:
model = NanoDetPlus(arch="m", num_classes=80)
```

In `model.train()` mode, calling `model(images)` returns raw head outputs for loss computation. In eval mode (unless `export_mode` is set), it returns the head output with `.detections` attached: a list of per-image dicts with `boxes`, `scores`, and `labels`.
