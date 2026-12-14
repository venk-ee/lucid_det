# COCO8

`data/coco8` is a small 8-image COCO dataset (4 train, 4 val) bundled in the repository for fast smoke tests and debugging.

## Layout

```text
data/coco8/
├── annotations/
│   ├── instances_train.json
│   └── instances_val.json
├── images/
│   ├── train/   # 4 images
│   └── val/     # 4 images
├── labels/      # unused by lucid_det (COCO JSON is used instead)
├── LICENSE
└── README.md
```

## Smoke-Test Commands

Run a 2-epoch end-to-end check (train + COCO eval + checkpoint save) for any model family:

### NanoDet-Plus

```bash
./train.sh python training_scripts/nanodet_plus/train.py \
  --arch m \
  --data-root data/coco8 \
  --train-img images/train \
  --train-ann annotations/instances_train.json \
  --val-img images/val \
  --val-ann annotations/instances_val.json \
  --epochs 2 --batch-size 2 --workers 0
```

### RTMDet

```bash
./train.sh rtmdet \
  --arch tiny \
  --data-root data/coco8 \
  --train-img images/train \
  --train-ann annotations/instances_train.json \
  --val-img images/val \
  --val-ann annotations/instances_val.json \
  --epochs 2 --batch-size 2 --workers 0
```

### YOLOX

```bash
./train.sh yolox \
  --arch tiny \
  --data-root data/coco8 \
  --train-img images/train \
  --train-ann annotations/instances_train.json \
  --val-img images/val \
  --val-ann annotations/instances_val.json \
  --epochs 2 --batch-size 2 --workers 0
```

### YOLOv1

```bash
./train.sh yolov1 \
  --num-classes 80 \
  --data-root data/coco8 \
  --train-img images/train \
  --train-ann annotations/instances_train.json \
  --val-img images/val \
  --val-ann annotations/instances_val.json \
  --epochs 2 --batch-size 2 --workers 0
```
