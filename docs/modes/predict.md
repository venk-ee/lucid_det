# Predict

Run single-image inference from the CLI with [`tools/infer.py`](../../tools/infer.py) or call any detector directly in Python.

## CLI Inference (`tools/infer.py`)

`tools/infer.py` reads checkpoint metadata (`model_config`, `data_config`, `family`, or `CheckpointEnvelope` `meta`) when available and supports `rtmdet`, `yolox`, `nanodet_plus`, and `yolov1`:

```bash
./train.sh python tools/infer.py \
  --img data/coco8/images/val/000000000036.jpg \
  --weights checkpoints/rtmdet_s.pth \
  --out outputs/pred.jpg \
  --conf 0.35
```

### `tools/infer.py` Flags

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--img` | required | Path to input image |
| `--weights` | required | Path to `.pth`, `.pt`, or `.safetensors` checkpoint |
| `--family` | from checkpoint (or `rtmdet`) | Detector family: `rtmdet`, `yolox`, `nanodet_plus`, `yolov1` |
| `--arch` | from checkpoint (or `m` for `nanodet_plus`, `tiny` otherwise) | Architecture scale variant |
| `--img-size` | from checkpoint (or `640`) | Square inference resolution |
| `--num-classes` | from checkpoint (or `80`) | Number of classes |
| `--split-size` | from checkpoint (or `7`) | YOLOv1 grid size `S` |
| `--num-boxes` | from checkpoint (or `2`) | YOLOv1 boxes per cell `B` |
| `--conf`, `--thr` | `0.3` | Confidence score threshold |
| `--allow-partial-weights` | `False` | Load with `strict=False` and warn on key mismatches |
| `--out` | `outputs/vis.jpg` | Output image path |
| `--device` | `cuda` if available else `cpu` | Execution device |

## Python Inference

All `SingleStageDetector` models return detections the same way in `eval()` mode. NanoDet-Plus skips its training-only AGM branch in `eval()`.

```python
import torch
from models import build_detector

model = build_detector(
    "nanodet_plus", arch="m", num_classes=80, checkpoint="work_dirs/nanodet_plus/best.pth"
)
model.eval()

x = torch.randn(1, 3, 416, 416)  # preprocessed & ImageNet-normalized BCHW tensor
with torch.no_grad():
    out = model(x)

det = out.detections[0]
print(det["boxes"], det["scores"], det["labels"])  # boxes in xyxy pixel coordinates
```

`checkpoints/rtmdet_s.pth` is created by the `convert_weights.py` step in [Quickstart](../quickstart.md); `outputs/` is created by `infer.py`.

### Export Mode (Raw Head Outputs)

Set `model.export_mode = True` before `model(x)` to skip postprocessing/NMS (and the AGM on NanoDet-Plus). RTMDet/YOLOX/YOLOv1 return `(pred_boxes, pred_cls.sigmoid())`; NanoDet-Plus returns its head output object (no detections, `aux_outputs` is `None`):

```python
model.eval()
model.export_mode = True
with torch.no_grad():
    raw_outputs = model(x)
```
