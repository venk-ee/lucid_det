"""
NanoDet-Plus ONNX export launcher.
"""

import sys
from pathlib import Path
from typing import Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from export_scripts.common import ExportResult, run_family_export


def main(argv: Optional[Sequence[str]] = None) -> ExportResult:
    """Run NanoDet-Plus ONNX export and ONNXRuntime parity verification."""
    return run_family_export(
        family="nanodet_plus",
        default_img_size=416,
        argv=argv,
    )


if __name__ == "__main__":
    main()
