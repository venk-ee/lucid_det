# RTMDet

Real-time anchor-free detector built with `CSPNeXt`, `CSPNeXtPAFPN`, and `SepBNHead`. Implemented in pure PyTorch (Apache-2.0).

## Architecture

- **Backbone**: [`CSPNeXt`](../../backbones/cspnext.py): CSP blocks with large-kernel depthwise convolutions, channel attention, and SPPF. Outputs `[P3, P4, P5]` at strides `(8, 16, 32)`.
- **Neck**: [`CSPNeXtPAFPN`](../../necks/cspnext_pafpn.py): top-down + bottom-up feature pyramid with CSPNeXt blocks.
- **Head**: [`SepBNHead`](../../heads/sep_bn_head.py): shared conv weights across strides with per-level BatchNorm layers (`share_conv=True`).
- **Assigner & Losses**: `dynamic_soft_label_assign` (SimOTA) with `QualityFocalLoss` + `CIoULoss` (default in [`training_scripts/rtmdet/config.py`](../../training_scripts/rtmdet/config.py)).
- **Model class**: [`RTMDet`](../../models/rtmdet.py)

## Variants

Defined in `CSPNeXt.PRESETS` ([`backbones/cspnext.py`](../../backbones/cspnext.py)):

| `arch` | Deepen | Widen | Depthwise (`neck` & `backbone`) |
| :--- | :--- | :--- | :--- |
| `tiny` | `0.167` | `0.375` | `False` (backbone and neck) |
| `tiny-dw` | `0.167` | `0.375` | `True` (backbone and neck) |
| `s` | `0.333` | `0.5` | `False` |
| `m` | `0.667` | `0.75` | `False` |
| `l` | `1.0` | `1.0` | `False` |

`tiny-dw` is an architecture variant only: there is no `rtmdet_tiny-dw` weights preset and no hosted tiny-dw weights.

## Python Usage

```python
import torch
from models import RTMDet

model = RTMDet(arch="s", num_classes=80)
x = torch.randn(1, 3, 640, 640)

model.train()
train_out = model(x)

model.eval()
with torch.no_grad():
    det_out = model(x)
print(det_out.detections[0]["boxes"].shape)
```

## CLI Training & Inference

```bash
./train.sh rtmdet --arch s --epochs 100 --batch-size 16

./train.sh python tools/convert_weights.py --preset rtmdet_s

./train.sh python tools/infer.py \
  --img data/coco8/images/val/000000000036.jpg \
  --weights checkpoints/rtmdet_s.pth \
  --out outputs/rtmdet_pred.jpg
```
