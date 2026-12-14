# YOLOv1

Classic single-stage grid detector built with `Darknet24` and `YOLOv1Head`. Implemented in pure PyTorch (Apache-2.0).

## Architecture

- **Backbone**: [`Darknet24`](../../backbones/darknet24.py): 24-layer Darknet feature extractor (`out_channels=(1024,)`; single level, stride 64).
- **Neck**: [`IdentityNeck`](../../necks/identity.py): direct passthrough.
- **Head**: [`YOLOv1Head`](../../heads/yolov1_head.py): FC head whose forward returns a `DetectionOutput` (decoded `pred_boxes`/`pred_cls`); the raw `S x S x (B*5+C)` grid is attached as `.raw_preds`.
- **Losses**: [`YOLOv1Loss`](../../losses/yolov1_loss.py) + `encode_yolov1_targets`: dense grid MSE loss (currently supports `num_boxes=2`).
- **Model class**: [`YOLOv1`](../../models/yolov1.py)

## Configuration Parameters

Unlike RTMDet/YOLOX/NanoDet-Plus, `YOLOv1` has no multi-scale `arch` presets. Its grid and head geometry are controlled by:

| Parameter | Default (model) | Default (`training_scripts/yolov1/config.py`) | Description |
| :--- | :--- | :--- | :--- |
| `num_classes` | `20` | `20` | Foreground classes (VOC default) |
| `split_size` (`S`) | `7` | `7` | Grid cells per side (`7x7`) |
| `num_boxes` (`B`) | `2` | `2` | Bounding boxes predicted per cell |
| `img_size` | `640.0` | `(448, 448)` in `DataConfig` (not passed to `YOLOv1()` by train.py; head keeps 640.0) | Input image size |

## Python Usage

```python
import torch
from models import YOLOv1

model = YOLOv1(num_classes=20, split_size=7, num_boxes=2, img_size=448.0)
x = torch.randn(1, 3, 448, 448)

model.train()
grid_out = model(x)  # DetectionOutput; grid_out.raw_preds.shape == (1, 7, 7, 30)

model.eval()
with torch.no_grad():
    det_out = model(x)
```

## CLI Training & Inference

```bash
./train.sh yolov1 --epochs 135 --batch-size 16

./train.sh python tools/infer.py \
  --family yolov1 \
  --img data/coco8/images/val/000000000036.jpg \
  --weights work_dirs/yolov1_voc/best.pth \
  --out outputs/yolov1_pred.jpg
```
