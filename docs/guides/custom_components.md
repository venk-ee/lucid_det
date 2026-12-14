# Custom Components

`lucid_det` uses explicit Python dictionary maps (`BACKBONE_MAP`, `NECK_MAP`, `HEAD_MAP`, `MODEL_MAP`, `CLS_LOSS_MAP`, `BOX_LOSS_MAP`, `ASSIGNER_MAP`) and direct module injection on [`SingleStageDetector`](../../models/single_stage.py).

## Swapping Components via Injection

All detector classes (`RTMDet`, `YOLOX`, `NanoDetPlus`, `YOLOv1`) accept `backbone=`, `neck=`, and `head=` arguments:

```python
from backbones import build_backbone
from necks import build_neck
from heads import build_head
from models import SingleStageDetector

backbone = build_backbone("shufflenetv2", arch="1.0x")
neck = build_neck(
    "ghost_pan", in_channels=backbone.out_channels, out_channels=96, in_strides=backbone.strides
)
head = build_head(
    "nanodet_plus_head", num_classes=80, in_channels=96, feat_channels=96, strides=neck.strides
)

model = SingleStageDetector(backbone=backbone, neck=neck, head=head)
```

## Component Contracts

To plug in your own pure PyTorch module:

- **Backbone**: `forward(x)` returns a `List[Tensor]` (e.g. `[P3, P4, P5]`) and exposes `.out_channels` and `.strides`.
- **Neck**: `forward(feats)` takes `List[Tensor]` and returns `List[Tensor]`, exposes `.out_channels`, and exposes `.strides` if it changes strides (otherwise the detector falls back to `backbone.strides`).
- **Head**: `forward(feats)` returns a head output object/namedtuple/dict compatible with your loss and `SingleStageDetector.postprocess()`.

## Registering in Package Maps

Each package exposes its map in `__init__.py`:

| Package | Map | Builder |
| :--- | :--- | :--- |
| [`backbones`](../../backbones/__init__.py) | `BACKBONE_MAP` | `build_backbone(name, **kwargs)` |
| [`necks`](../../necks/__init__.py) | `NECK_MAP` | `build_neck(name, **kwargs)` |
| [`heads`](../../heads/__init__.py) | `HEAD_MAP` | `build_head(name, **kwargs)` |
| [`models`](../../models/__init__.py) | `MODEL_MAP` | `build_detector(name_or_cls, **kwargs)` |
| [`assigners`](../../assigners/__init__.py) | `ASSIGNER_MAP` | `build_assigner(name, **kwargs)` |
| [`losses`](../../losses/__init__.py) | `CLS_LOSS_MAP`, `BOX_LOSS_MAP` | `resolve_cls_loss(name)`, `resolve_box_loss(name)` |

Register a custom module by adding it to the corresponding map (either in your script at runtime or in the package `__init__.py`):

```python
import torch.nn as nn
from backbones import BACKBONE_MAP, build_backbone


class MyBackbone(nn.Module):
    out_channels = [64, 128, 256]
    strides = (8, 16, 32)

    def forward(self, x): ...


BACKBONE_MAP["my_backbone"] = MyBackbone
bb = build_backbone("my_backbone")
```
