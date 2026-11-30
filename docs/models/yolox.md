# YOLOX

Anchor-free decoupled detector built with `CSPDarknet`, `YOLOXPAFPN`, and `YOLOXHead`. Implemented in pure PyTorch (Apache-2.0).

## Architecture

- **Backbone**: [`CSPDarknet`](../../backbones/cspdarknet.py): 6x6 stem + Dark2 to Dark5 stages with SPPF. Outputs `[P3, P4, P5]` at strides `(8, 16, 32)`.
- **Neck**: [`YOLOXPAFPN`](../../necks/pafpn.py): FPN + PAN feature fusion with `num_csp_blocks` scaled by model depth.
- **Head**: [`YOLOXHead`](../../heads/yolox_head.py): decoupled classification and regression/objectness branches.
- **Assigner & Losses**: [`DynamicSoftLabelAssigner`](../../assigners/simota.py) (`SimOTA`) with `det_loss` (`qfl` + `ciou` by default in [`training_scripts/yolox/config.py`](../../training_scripts/yolox/config.py); also supports `BCEWithLogitsLoss` + `IoULoss`).
- **Model class**: [`YOLOX`](../../models/yolox.py)

## Variants

Defined in `CSPDarknet.PRESETS` ([`backbones/cspdarknet.py`](../../backbones/cspdarknet.py)):

| `arch` | Depth multiplier | Width multiplier |
| :--- | :--- | :--- |
| `tiny` | `0.33` | `0.375` |
| `s` | `0.33` | `0.50` |
| `m` | `0.67` | `0.75` |
| `l` | `1.00` | `1.00` |
| `x` | `1.33` | `1.25` |

## Python Usage

```python
import torch
from models import YOLOX

model = YOLOX(arch="s", num_classes=80)
x = torch.randn(1, 3, 640, 640)

model.train()
train_out = model(x)

model.eval()
with torch.no_grad():
    det_out = model(x)
```

## CLI Training & Inference

```bash
./train.sh yolox --arch s --epochs 100 --batch-size 16

./train.sh python tools/convert_weights.py --preset yolox_s

./train.sh python tools/infer.py \
  --img data/coco8/images/val/000000000036.jpg \
  --weights checkpoints/yolox_s.pth \
  --out outputs/yolox_pred.jpg
```
