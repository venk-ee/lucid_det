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

NanoDet-Plus presets are separate (`weights/nanodet_plus.py`) and use the `convert_nanodet_plus(src, dst, preset=...)` function, not this CLI.

## Converting Checkpoints

```bash
./train.sh python tools/convert_weights.py --preset rtmdet_s
./train.sh python tools/convert_weights.py --preset rtmdet_s --format safetensors
./train.sh python tools/convert_weights.py --preset yolov1_voc --weights /path/to/yolov1.pth
./train.sh python tools/convert_weights.py --all --output-dir checkpoints --format both
```

`--all` also tries `yolov1_voc`, which has no URL — it needs a local file via cache hint or a single-preset `--weights` run.

Use `--format` (`pth`, `safetensors`, or `both`; default `pth`) to choose the output format. A preset is saved only after its keys match exactly, `load_state_dict(..., strict=True)` succeeds, and a dummy forward pass passes.

## Checkpoint Envelope & Loading

Converted `.pth` checkpoints are saved as `{"model": state_dict, "meta": envelope}`. `.safetensors` files store the tensors plus the same envelope as a JSON string under safetensors metadata key `meta`. Envelope fields: `version`, `family`, `arch`, `num_classes`, `color_space`, `mean`, `std`, `input_size`, `source`, `created_at`.

Both `.pth`/`.pt` and `.safetensors` checkpoints are supported by [`tools/infer.py`](../../tools/infer.py) and `build_detector(..., checkpoint=...)` via [`weights/io.py`](../../weights/io.py).

`tools/infer.py` reads family, arch, num_classes, and input_size from checkpoint metadata, so you only need `--img` and `--weights`. It does not read meta mean/std/color_space (normalization is hardcoded):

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
