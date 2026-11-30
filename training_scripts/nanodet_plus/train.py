"""
NanoDet-Plus Training Script.
Wires NanoDetPlus, NanoDetPlusLoss, COCO datasets, and unified generic_train runner.
"""

import argparse
import os
import sys
from dataclasses import dataclass
from typing import Any, Callable

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch

from losses import NanoDetPlusLoss
from models import NanoDetPlus
from runners import generic_train, set_seed
from training_scripts.base_config import BaseTrainConfig
from training_scripts.common import add_common_training_args, apply_common_training_args


@dataclass
class NanoDetPlusModelConfig:
    """Persisted NanoDet-Plus architecture settings for checkpoint reconstruction."""

    arch: str = "m"
    use_aux: bool = True
    num_classes: int = 80


def build_model(
    cfg: BaseTrainConfig,
    device: torch.device,
    arch: str = "m",
    use_aux: bool = True,
) -> NanoDetPlus:
    """Instantiate NanoDetPlus model and move it to the target device."""
    return NanoDetPlus(arch=arch, num_classes=cfg.data.num_classes, use_aux=use_aux).to(device)


def build_loss_fn() -> Callable:
    """Build NanoDetPlusLoss closure matching the runner's (outputs, targets) contract."""
    criterion = NanoDetPlusLoss()

    def loss_fn(outputs: Any, targets: dict[str, Any]) -> Any:
        return criterion(
            model_out=outputs,
            gt_boxes_list=targets["gt_boxes"],
            gt_labels_list=targets["gt_labels"],
        )

    return loss_fn


def run_training(cfg: BaseTrainConfig, arch: str = "m", use_aux: bool = True) -> Any:
    """Execute unified training loop for NanoDetPlus."""
    set_seed(cfg.seed)
    raw_device = getattr(cfg.optim, "device", None)
    device = torch.device(
        raw_device if raw_device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    cfg.optim.device = str(device)
    cfg.model = NanoDetPlusModelConfig(  # type: ignore[attr-defined]
        arch=arch,
        use_aux=use_aux,
        num_classes=cfg.data.num_classes,
    )
    model = build_model(cfg, device=device, arch=arch, use_aux=use_aux)
    loss_fn = build_loss_fn()
    return generic_train(model=model, loss_fn=loss_fn, cfg=cfg, family_tag="nanodet_plus")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train NanoDet-Plus on COCO format dataset")
    parser.add_argument(
        "--arch",
        type=str,
        default="m",
        choices=["m-0.5x", "m", "m-1.5x"],
        help="NanoDet-Plus model preset",
    )
    parser.add_argument(
        "--no-aux",
        action="store_true",
        help="Disable training-only AGM auxiliary head",
    )
    add_common_training_args(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = BaseTrainConfig()
    cfg.data.img_size = (416, 416)
    cfg.optim.lr = 1e-3
    cfg.work_dir = "work_dirs/nanodet_plus"
    apply_common_training_args(cfg, args)
    run_training(cfg, arch=args.arch, use_aux=not args.no_aux)


if __name__ == "__main__":
    main()
