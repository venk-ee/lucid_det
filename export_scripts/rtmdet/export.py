"""
RTMDet ONNX export launcher.
"""

import sys
from pathlib import Path
from typing import Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from export_scripts.common import ExportResult, run_family_export
from training_scripts.rtmdet.config import TrainConfig


def main(argv: Optional[Sequence[str]] = None) -> ExportResult:
    """Run RTMDet ONNX export and ONNXRuntime parity verification."""
    cfg = TrainConfig()
    img_size = cfg.data.img_size[0] if isinstance(cfg.data.img_size, tuple) else cfg.data.img_size
    return run_family_export(
        family="rtmdet",
        default_img_size=int(img_size),
        default_arch=cfg.model.arch,
        argv=argv,
    )


if __name__ == "__main__":
    main()
