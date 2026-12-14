# Datasets

`lucid_det` uses COCO-format JSON annotations via [`DetDataset`](../../datasets/det_dataset.py). It does **not** use YOLO `.txt` label files.

## Expected Directory Layout

By default, [`DataConfig`](../../training_scripts/base_config.py) looks for:

```text
data/
├── annotations/
│   ├── instances_train2017.json
│   └── instances_val2017.json
├── train2017/
└── val2017/
```

YOLOv1 overrides these defaults (`training_scripts/yolov1/config.py`): `annotations/voc07_train.json`, `annotations/voc07_val.json`, `images/` for both splits, 20 classes, 448px.

Place COCO 2017 under `data/` yourself. Training does not download it.

You can override every path on the CLI with `--data-root`, `--train-img`, `--train-ann`, `--val-img`, and `--val-ann`.

## Box Format Convention

- **COCO JSON input**: Annotations in `instances_*.json` use standard COCO `[x, y, w, h]` pixel coordinates.
- **Internal pipeline**: `build_det_transform` converts boxes to absolute pixel `xyxy` (`[x1, y1, x2, y2]`) tensors. Model predictions use the same `xyxy` format.

## Custom COCO Dataset Checklist

1. Prepare `train` and `val` image folders and COCO-format JSON files (`images`, `annotations`, `categories`).
   - If you have Pascal VOC XML annotations, [`tools/convert_voc_to_coco.py`](../../tools/convert_voc_to_coco.py) converts them to COCO JSON.
2. Pass your paths and class count to any training script:

```bash
./train.sh rtmdet \
  --arch s \
  --num-classes 5 \
  --data-root /path/to/my_dataset \
  --train-img images/train \
  --train-ann annotations/instances_train.json \
  --val-img images/val \
  --val-ann annotations/instances_val.json \
  --epochs 50 \
  --batch-size 16
```

`DetDataset` reads `categories` sorted by `id` (up to `num_classes`) and maps them to `0..num_classes-1` automatically.
