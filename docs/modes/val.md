# Val

Validation runs automatically at the end of training epochs inside [`generic_train`](../../runners/generic_runner.py) whenever `val_img` and `val_ann` exist on disk.

## How Validation Runs

1. [`generic_train`](../../runners/generic_runner.py) builds a validation `DataLoader` with the configured val transform (default `build_det_transform(img_size=cfg.data.img_size, is_train=False)`; RTMDet/YOLOX pass BGR variants) and, when `compute_map` is true, a [`COCOEvaluator`](../../engine/evaluator.py).
2. Every `cfg.eval.eval_interval` epochs (default `1`) and on the final epoch, it calls [`val_one_epoch`](../../runners/det_runner.py) on `ema.module` (if EMA is active) or `model`.
3. `val_one_epoch` switches the model to `eval()`, runs inference, rescales boxes to original image coordinates (`scale_boxes`), maps labels back to COCO category IDs via `label2cat` (dataset first, then evaluator, then `label + 1`), and runs COCO bbox evaluation when an evaluator is present.

## Metrics Reported

[`eval_bbox`](../../engine/evaluator.py) uses `faster-coco-eval` (falling back to `pycocotools`) and returns:

- `mAP_50_95` (COCO primary AP @[0.50:0.95])
- `mAP_50` (AP @0.50)
- `mAP_75` (AP @0.75)
- `mAP_s`, `mAP_m`, `mAP_l` (small, medium, large object AP)

## Standalone CLI Evaluation

RTMDet, YOLOX, and YOLOv1 have eval launchers (NanoDet-Plus does not):

`./train.sh python training_scripts/rtmdet/eval.py --weights <checkpoint.pth> --arch s`

Shared eval flags (`training_scripts/common.py`): `--weights`, `--batch-size`, `--workers`, `--score-thresh`, `--nms-thresh`, plus `--data-root`, `--val-img`, `--val-ann`, `--img-size`, `--num-classes`, `--device`, `--work-dir`. RTMDet/YOLOX eval also accepts `--rgb`.

## Standalone Evaluation in Python

You can run validation directly on a model and `DataLoader`. Match the model's training preprocessing (RTMDet/YOLOX use BGR eval transforms; the example below uses the default RGB transform):

```python
from datasets import DetDataset, det_collate
from engine import COCOEvaluator
from runners import val_one_epoch
from transforms import build_det_transform
from torch.utils.data import DataLoader

val_ds = DetDataset(
    root="data/coco8/images/val",
    ann_file="data/coco8/annotations/instances_val.json",
    transform=build_det_transform(img_size=(640, 640), is_train=False),
    num_classes=80,
)
val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, collate_fn=det_collate)
evaluator = COCOEvaluator("data/coco8/annotations/instances_val.json")

# `model` must already be loaded (see Modes: Predict for `build_detector` examples).
metrics = val_one_epoch(model, val_loader, device="cuda", evaluator=evaluator)
print(metrics)
```
