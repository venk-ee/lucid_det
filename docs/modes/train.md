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
| `--cooldown-epochs` | `optim.cooldown_epochs` | Final epochs to switch from train augmentations to clean val transforms |

### Family-Specific Flags

- **RTMDet & YOLOX**: `--arch` (`tiny`, `tiny-dw`, `s`, `m`, `l` for RTMDet; `tiny`, `s`, `m`, `l`, `x` for YOLOX)
- **NanoDet-Plus**: `--arch` (`m-0.5x`, `m`, `m-1.5x`), `--no-aux` (disables training-only AGM auxiliary head)
- **YOLOv1**: `--split-size` (default `7`), `--num-boxes` (`2`)

## Training Loop Details

Inside [`generic_train`](../../runners/generic_runner.py) and [`train_one_epoch`](../../runners/det_runner.py):

- **Optimizer & LR**: `AdamW` with zero weight decay on bias and 1D norm parameters (`build_optimizer`), plus warmup + cosine decay (`build_lr_scheduler`).
- **AMP**: Enabled on CUDA (`use_amp=True`), using `bfloat16` when supported by the GPU and `float16` with `GradScaler` otherwise.
- **EMA**: [`ModelEMA`](../../engine/ema.py) tracks exponential moving average weights (`ema_decay=0.9998`) and is used for validation.
- **Cooldown**: When `--cooldown-epochs > 0`, the last `N` epochs switch the training DataLoader to `build_det_transform(..., is_train=False)`.
- **Checkpoints**: Saves `last.pth` every epoch and `best.pth` when validation `mAP_50_95` (or `mAP_50` / lowest loss) improves.
