# Quickstart

Get `lucid_det` running locally, verify the models, run a smoke train on `coco8`, and test inference.

## 1. Install

Using [`uv`](https://github.com/astral-sh/uv) (recommended):

```bash
git clone https://github.com/venk-ee/lucid_det.git
cd lucid_det
uv sync
```

## 2. Sanity Check

Run the built-in forward/backward/NMS check across RTMDet, YOLOX, NanoDet-Plus, and YOLOv1:

```bash
./train.sh python tools/sanity.py
```

`train.sh` sets up any `.venv` cuDNN shared library paths automatically and runs via `uv run python` when no virtualenv is active. You can also run `uv run python tools/sanity.py` directly.

For full training, place COCO 2017 under `data/` (`train2017/`, `val2017/`, `annotations/`) and run training without the `coco8` flags below (YOLOv1 defaults differ; see [Modes: Train](modes/train.md)). Nothing is downloaded for you. `coco8` below is only a smoke test.

## 3. Smoke Train on `coco8`

Run a quick 2-epoch training check using the bundled [data/coco8](../data/coco8) dataset (4 train images, 4 val images):

```bash
./train.sh python training_scripts/nanodet_plus/train.py \
  --data-root data/coco8 \
  --train-img images/train \
  --train-ann annotations/instances_train.json \
  --val-img images/val \
  --val-ann annotations/instances_val.json \
  --epochs 2 --batch-size 2 --workers 0
```

RTMDet, YOLOX, and YOLOv1 smoke commands: see [Datasets: COCO8](datasets/coco8.md).

Checkpoints go under `work_dirs/<exp>/`: `last.pth` every epoch, `best.pth` only when validation improves. See [Modes: Train](modes/train.md) and [Datasets: COCO8](datasets/coco8.md) for more options.

## 4. Convert Weights & Run Inference

Download and convert an official pretrained checkpoint, then run inference on a `coco8` image:

```bash
./train.sh python tools/convert_weights.py --preset rtmdet_s
./train.sh python tools/infer.py \
  --img data/coco8/images/val/000000000036.jpg \
  --weights checkpoints/rtmdet_s.pth \
  --out outputs/pred_rtmdet.jpg \
  --thr 0.35
```

See [Modes: Predict](modes/predict.md) and [Guides: Weights](guides/weights.md) for details.

## 5. Run Tests

```bash
uv run pytest tests/
```
