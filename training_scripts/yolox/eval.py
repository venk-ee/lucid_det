"""
YOLOX evaluation launcher.
Constructs YOLOX, parses evaluation arguments, and delegates to generic_eval.
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from runners import generic_eval, set_seed
from training_scripts.common import add_common_eval_args, apply_common_eval_args
from training_scripts.yolox.config import TrainConfig
from training_scripts.yolox.train import build_model, build_yolox_transform


def run_eval(
    cfg: TrainConfig, weights_path: Optional[str] = None, bgr: bool = True
) -> Dict[str, Any]:
    """Execute YOLOX evaluation lifecycle via generic_eval."""
    set_seed(cfg.seed)
    device = torch.device(cfg.optim.device)
    model = build_model(cfg, device)

    print("==================================================")
    print(f"Initializing YOLOX Evaluation: {cfg.exp_name} (arch={cfg.model.arch})")
    print(f"Device: {device} | Weights: {weights_path or 'None (random init)'}")
    print(f"Work dir: {cfg.work_dir}")
    print("==================================================")

    return generic_eval(
        cfg=cfg,
        model=model,
        weights_path=weights_path,
        family_tag="yolox",
        val_transform=build_yolox_transform(cfg.data.img_size, is_train=False, bgr=bgr),
    )


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for YOLOX evaluation."""
    parser = argparse.ArgumentParser(description="LucidDet YOLOX Evaluation Launcher")
    add_common_eval_args(parser)
    parser.add_argument(
        "--arch",
        type=str,
        default=None,
        help="Override model architecture scale (tiny, s, m, l, x)",
    )
    parser.add_argument(
        "--rgb",
        action="store_true",
        help="Use RGB ImageNet-normalized input instead of BGR [0, 255] (default: BGR)",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    cfg = TrainConfig()
    apply_common_eval_args(cfg, args)
    if args.arch is not None:
        cfg.model.arch = args.arch
    run_eval(cfg, weights_path=args.weights, bgr=not args.rgb)
