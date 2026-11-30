# Val

Validation runs automatically at the end of training epochs inside [`generic_train`](../../runners/generic_runner.py) whenever `val_img` and `val_ann` exist on disk.

## How Validation Runs

1. [`generic_train`](../../runners/generic_runner.py) builds a validation `DataLoader` using `build_det_transform(img_size=cfg.data.img_size, is_train=False)` and creates a [`COCOEvaluator`](../../engine/evaluator.py).
2. Every `cfg.eval.eval_interval` epochs (default `1`) and on the final epoch, it calls [`val_one_epoch`](../../runners/det_runner.py) on `ema.module` (if EMA is active) or `model`.
3. `val_one_epoch` switches the model to `eval()`, runs inference, rescales predicted boxes back to original image coordinates (`scale_boxes`), maps 0-indexed labels back to COCO category IDs via `evaluator.label2cat`, and runs COCO bbox evaluation.

## Metrics Reported

[`eval_bbox`](../../engine/evaluator.py) uses `faster-coco-eval` (falling back to `pycocotools`) and returns:

- `mAP_50_95` (COCO primary AP @[0.50:0.95])
- `mAP_50` (AP @0.50)
- `mAP_75` (AP @0.75)
- `mAP_s`, `mAP_m`, `mAP_l` (small, medium, large object AP)

## Standalone Evaluation in Python

You can run validation directly on any trained model and `DataLoader`:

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

metrics = val_one_epoch(model, val_loader, device="cuda", evaluator=evaluator)
print(metrics)
```
