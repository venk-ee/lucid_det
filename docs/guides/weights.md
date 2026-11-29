# Weights

Convert official pretrained checkpoints into pure PyTorch `lucid_det` checkpoints using [`tools/convert_weights.py`](../../tools/convert_weights.py) and [`weights/`](../../weights/__init__.py).

## Registered Presets

List all presets and whether they have a local cache or remote URL:

```bash
./train.sh python tools/convert_weights.py --list
```

Currently registered presets:

| Preset | Family | Arch | Classes | Input | Source |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `rtmdet_l` | `rtmdet` | `l` | `80` | `640x640` | URL (OpenMMLab) |
| `rtmdet_m` | `rtmdet` | `m` | `80` | `640x640` | URL (OpenMMLab) |
| `rtmdet_s` | `rtmdet` | `s` | `80` | `640x640` | URL (OpenMMLab) |
| `rtmdet_tiny` | `rtmdet` | `tiny` | `80` | `640x640` | URL (OpenMMLab) |
| `yolox_x` | `yolox` | `x` | `80` | `640x640` | URL (Megvii) |
| `yolox_l` | `yolox` | `l` | `80` | `640x640` | URL (Megvii) |
| `yolox_m` | `yolox` | `m` | `80` | `640x640` | URL (Megvii) |
| `yolox_s` | `yolox` | `s` | `80` | `640x640` | URL (Megvii) |
| `yolox_tiny` | `yolox` | `tiny` | `80` | `416x416` | URL (Megvii) |
| `yolov1_voc` | `yolov1` | `darknet24` | `20` | `448x448` | Local file via `--weights` |

## Converting Checkpoints

```bash
./train.sh python tools/convert_weights.py --preset rtmdet_s
./train.sh python tools/convert_weights.py --preset rtmdet_s --format safetensors
./train.sh python tools/convert_weights.py --preset yolov1_voc --weights /path/to/yolov1.pth
./train.sh python tools/convert_weights.py --all --output-dir checkpoints --format both
```

Use `--format` (`pth`, `safetensors`, or `both`; default `pth`) to choose the output format. Each conversion runs `strict=True` `load_state_dict` plus a dummy forward pass before saving.

## Checkpoint Envelope & Loading

Converted checkpoints are saved as `{"model": state_dict, "meta": envelope_dict}` (or tensor weights + `__metadata__` for `.safetensors`) using [`CheckpointEnvelope`](../../weights/base.py) (`family`, `arch`, `num_classes`, `color_space`, `mean`, `std`, `input_size`, `source`).

Both `.pth`/`.pt` and `.safetensors` checkpoints are supported by [`tools/infer.py`](../../tools/infer.py) and `build_detector(..., checkpoint=...)` via [`weights/io.py`](../../weights/io.py).

[`tools/infer.py`](../../tools/infer.py) reads `meta` automatically so you only need `--img` and `--weights`:

```bash
./train.sh python tools/infer.py \
  --img data/coco8/images/val/000000000036.jpg \
  --weights checkpoints/rtmdet_s.pth \
  --out outputs/pred.jpg
```

In Python, pass `checkpoint=...` to any [`SingleStageDetector`](../../models/single_stage.py) or `build_detector(...)`:

```python
from models import build_detector

model = build_detector("rtmdet", arch="s", num_classes=80, checkpoint="checkpoints/rtmdet_s.pth")
```
