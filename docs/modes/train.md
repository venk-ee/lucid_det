# Train

All detector families train through [`generic_train`](../../runners/generic_runner.py), configured via [`BaseTrainConfig`](../../training_scripts/base_config.py) and per-family `training_scripts/*/train.py` launchers.

## Launching Training

[`train.sh`](../../train.sh) sets up `.venv` cuDNN paths and dispatches to `uv run python` when needed:

```bash
./train.sh rtmdet --arch s --epochs 100
./train.sh yolox --arch s --epochs 100
./train.sh yolov1 --epochs 135

./train.sh python training_scripts/nanodet_plus/train.py --arch m --epochs 100
```

### Bundled-dataset fine-tune

On the bundled `coco8` dataset, the `coco8` flags from [Quickstart](../quickstart.md) are required. RTMDet/YOLOX/NanoDet-Plus defaults point at COCO 2017 under `data/`; YOLOv1 defaults point at VOC-converted files under `data/` (`annotations/voc07_*.json`, `images/`). None point at `coco8`. Nothing is downloaded automatically.

![Terminal recording: 12-epoch RTMDet-tiny fine-tune on coco8](../assets/luciddet_training.gif)

*Real fine-tune of pretrained RTMDet-tiny on `coco8` (4 val images, smoke test), sped up. Best val AP 0.657 (epoch 5), `best.pth` saved.*

```bash
./train.sh rtmdet \
  --arch tiny \
  --load-from checkpoints/rtmdet_tiny.pth \
  --data-root data/coco8 \
  --train-img images/train \
  --train-ann annotations/instances_train.json \
  --val-img images/val \
  --val-ann annotations/instances_val.json \
  --epochs 12 \
  --batch-size 16 \
  --workers 0 \
  --lr 2e-4 \
  --work-dir work_dirs/demo_ft
```

## Shared CLI Flags

Defined in [`training_scripts/common.py`](../../training_scripts/common.py) (`add_common_training_args`):

| Flag | Overrides | Description |
| :--- | :--- | :--- |
| `--epochs` | `optim.epochs` | Total training epochs |
| `--batch-size` | `data.batch_size` | Training batch size |
| `--lr` | `optim.lr` | Base learning rate |
| `--num-classes` | `model.num_classes`, `data.num_classes` | Number of foreground classes |
| `--data-root` | `data.data_root` | Root directory for dataset paths |
| `--train-img` | `data.train_img` | Training images folder (relative to `--data-root` or standalone) |
| `--train-ann` | `data.train_ann` | Training COCO JSON path |
| `--val-img` | `data.val_img` | Validation images folder |
| `--val-ann` | `data.val_ann` | Validation COCO JSON path |
| `--img-size` | `data.img_size` | Square input size in pixels (e.g. `640` or `416`) |
| `--work-dir` | `work_dir` | Directory where `last.pth` and `best.pth` are saved |
| `--workers` | `data.num_workers` | DataLoader worker count |
| `--device` | `optim.device` | Target device (`cuda` or `cpu`) |
| `--resume` | `optim.resume` | Checkpoint `.pth` path to resume training from |
| `--load-from` | `optim.load_from` | Path to pretrained `.pth` weights to initialize model (weights-only) |
| `--cooldown-epochs` | `optim.cooldown_epochs` | Last N epochs use clean val transforms |

### Family-Specific Flags

- **RTMDet & YOLOX**: `--arch` (`tiny`, `tiny-dw`, `s`, `m`, `l` for RTMDet; `tiny`, `s`, `m`, `l`, `x` for YOLOX); `--rgb` (use RGB input instead of default BGR)
- **NanoDet-Plus**: `--arch` (`m-0.5x`, `m`, `m-1.5x`), `--no-aux` (disables training-only AGM auxiliary head)
- **YOLOv1**: `--split-size` (default `7`); `--num-boxes` (default `2`; only `2` is supported)

## Training Loop Details

Inside [`generic_train`](../../runners/generic_runner.py) and [`train_one_epoch`](../../runners/det_runner.py):

- **Optimizer & LR**: `AdamW` with no weight decay on params with `ndim <= 1` or names ending in `.bias` (`build_optimizer`), plus warmup + cosine decay (`build_lr_scheduler`).
- **AMP**: Enabled on CUDA (`use_amp=True`), using `bfloat16` when supported by the GPU and `float16` with `GradScaler` otherwise.
- **EMA**: [`ModelEMA`](../../engine/ema.py) tracks exponential moving average weights (`ema_decay=0.9998`) and is used for validation.
- **Cooldown**: With `--cooldown-epochs > 0`, the last N epochs use the val transform for training.
- **Checkpoints**: Saves `last.pth` every epoch and `best.pth` when validation `mAP_50_95` (or `mAP_50` / lowest loss) improves.
