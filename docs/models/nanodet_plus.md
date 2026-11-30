# NanoDet-Plus

Lightweight anchor-free detector using `ShuffleNetV2`, `GhostPAN`, `NanoDetPlusHead`, Distribution Focal Loss (DFL), and a training-only Assign Guidance Module (AGM). Implemented in pure PyTorch (Apache-2.0).

## Architecture

- **Backbone**: [`ShuffleNetV2`](../../backbones/shufflenetv2.py): lightweight channel-shuffle backbone outputting 3 feature levels at strides `(8, 16, 32)`.
- **Neck**: [`GhostPAN`](../../necks/ghost_pan.py): GhostNet-based PAN neck with `num_extra_level=1`, producing 4 levels at strides `(8, 16, 32, 64)`.
- **Head**: [`NanoDetPlusHead`](../../heads/nanodet_plus_head.py): depthwise separable head predicting class scores and discrete `reg_max=7` DFL distance bins.
- **AGM (Training-Only)**: When `use_aux=True`, [`NanoDetPlus`](../../models/nanodet_plus.py) builds `aux_fpn` (`GhostPAN`) + `aux_head` (`NanoDetPlusHead`). During `eval()` or when `model.export_mode = True`, the auxiliary branch is bypassed.
- **Losses**: [`NanoDetPlusLoss`](../../losses/nanodet_plus_loss.py): `QualityFocalLoss` + `GIoULoss` + `DistributionFocalLoss`.

## Variants

Defined in `NanoDetPlus.ARCH_SETTINGS` ([`models/nanodet_plus.py`](../../models/nanodet_plus.py)):

| `arch` | `ShuffleNetV2` scale | `neck_channels` | `feat_channels` | `aux_channels` |
| :--- | :--- | :--- | :--- | :--- |
| `m-0.5x` | `0.5x` | `64` | `64` | `128` |
| `m` | `1.0x` | `96` | `96` | `192` |
| `m-1.5x` | `1.5x` | `128` | `128` | `256` |

## Python Usage

```python
import torch
from models import NanoDetPlus

model = NanoDetPlus(arch="m", num_classes=80, use_aux=True)
x = torch.randn(1, 3, 416, 416)

model.train()
train_out = model(x)
assert train_out.aux_outputs is not None

model.eval()
with torch.no_grad():
    det_out = model(x)

model.export_mode = True
with torch.no_grad():
    raw_out = model(x)
```

## CLI Training

`training_scripts/nanodet_plus/train.py` defaults to `img_size=(416, 416)` and `lr=1e-3`:

```bash
./train.sh python training_scripts/nanodet_plus/train.py \
  --arch m \
  --data-root data/coco8 \
  --train-img images/train \
  --train-ann annotations/instances_train.json \
  --val-img images/val \
  --val-ann annotations/instances_val.json \
  --epochs 10 --batch-size 4 --workers 0
```

Pass `--no-aux` to disable the training-only AGM auxiliary head.
