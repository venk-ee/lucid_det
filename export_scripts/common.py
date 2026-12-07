"""
Shared ONNX export and ONNXRuntime parity verification utilities for LucidDet.
Provides a uniform export wrapper around SingleStageDetector.forward_export
and shared CLI parsing for per-family export_scripts/<family>/export.py launchers.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from models import SingleStageDetector, build_detector
from runners import extract_state_dict
from weights.io import load_checkpoint_file


@dataclass
class ExportResult:
    """Summary of an ONNX export and optional ONNXRuntime verification run."""

    family: str
    arch: str
    onnx_path: Path
    input_shape: Tuple[int, int, int, int]
    output_shapes: Dict[str, Tuple[int, ...]]
    opset: int
    dynamic: bool
    verified: bool
    max_abs_diff: Optional[Dict[str, float]] = None


class _ExportWrapper(nn.Module):
    """Thin nn.Module wrapper delegating forward() to detector.forward_export()."""

    def __init__(self, model: SingleStageDetector) -> None:
        super().__init__()
        self.model = model

    def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.model.forward_export(images)


def _require_onnx_deps() -> Tuple[Any, Any]:
    """Import onnx and onnxruntime with an actionable install message if missing."""
    try:
        import onnx
        import onnxruntime as ort
    except ImportError as exc:
        raise ImportError(
            "ONNX export/verification requires 'onnx' and 'onnxruntime'. "
            "Install them with: uv sync --extra export"
        ) from exc
    return onnx, ort


def _read_checkpoint_hints(
    weights_path: Path, device: torch.device
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Load checkpoint state_dict and extract arch/data hints when present."""
    ckpt = load_checkpoint_file(weights_path, map_location=device, weights_only=False)
    hints: Dict[str, Any] = {}
    if isinstance(ckpt, dict):
        model_cfg = ckpt.get("model_config")
        if isinstance(model_cfg, dict):
            if model_cfg.get("arch"):
                hints["arch"] = model_cfg["arch"]
            if model_cfg.get("num_classes") is not None:
                hints["num_classes"] = int(model_cfg["num_classes"])
        data_cfg = ckpt.get("data_config")
        if isinstance(data_cfg, dict):
            if "num_classes" in data_cfg and "num_classes" not in hints:
                hints["num_classes"] = int(data_cfg["num_classes"])
            if "img_size" in data_cfg:
                sz = data_cfg["img_size"]
                hints["img_size"] = int(sz[0]) if isinstance(sz, (list, tuple)) else int(sz)
        meta = ckpt.get("meta")
        if isinstance(meta, dict):
            if meta.get("arch") and "arch" not in hints:
                hints["arch"] = meta["arch"]
            if meta.get("num_classes") is not None and "num_classes" not in hints:
                hints["num_classes"] = int(meta["num_classes"])
            if meta.get("input_size") is not None and "img_size" not in hints:
                sz = meta["input_size"]
                hints["img_size"] = int(sz[0]) if isinstance(sz, (list, tuple)) else int(sz)
    return extract_state_dict(ckpt), hints


def export_to_onnx(
    model: SingleStageDetector,
    onnx_path: str | Path,
    img_size: int | Tuple[int, int] = 640,
    batch_size: int = 1,
    opset: int = 17,
    dynamic: bool = False,
    device: str | torch.device = "cpu",
) -> Path:
    """
    Export a SingleStageDetector to ONNX using forward_export (decoded boxes + sigmoid scores).

    Args:
        model: Detector instance to export.
        onnx_path: Destination .onnx file path.
        img_size: Input spatial resolution as int (square) or (H, W).
        batch_size: Dummy input batch size used during tracing.
        opset: ONNX opset version (default: 17).
        dynamic: Enable dynamic batch, height, and width axes.
        device: Torch device for export tracing.

    Returns:
        Resolved Path to the exported ONNX file.
    """
    _require_onnx_deps()
    out_path = Path(onnx_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    h, w = (img_size, img_size) if isinstance(img_size, int) else (img_size[0], img_size[1])
    torch_device = torch.device(device)

    was_training = model.training
    was_export_mode = model.export_mode
    model.eval()
    model.export_mode = True
    model.to(torch_device)

    wrapper = _ExportWrapper(model).eval()
    dummy = torch.randn(batch_size, 3, h, w, device=torch_device)

    dynamic_axes = None
    if dynamic:
        dynamic_axes = {
            "images": {0: "batch", 2: "height", 3: "width"},
            "boxes": {0: "batch", 1: "num_anchors"},
            "scores": {0: "batch", 1: "num_anchors"},
        }

    try:
        with torch.no_grad():
            torch.onnx.export(
                wrapper,
                (dummy,),
                str(out_path),
                export_params=True,
                opset_version=opset,
                do_constant_folding=True,
                input_names=["images"],
                output_names=["boxes", "scores"],
                dynamic_axes=dynamic_axes,
                dynamo=False,
            )
    finally:
        model.export_mode = was_export_mode
        model.train(was_training)

    return out_path


def verify_onnx(
    onnx_path: str | Path,
    model: SingleStageDetector,
    img_size: int | Tuple[int, int] = 640,
    batch_size: int = 1,
    atol: float = 1e-2,
    rtol: float = 1e-3,
    device: str | torch.device = "cpu",
) -> Tuple[Dict[str, Tuple[int, ...]], Dict[str, float]]:
    """
    Validate ONNX graph structure and verify numerical parity against PyTorch forward_export.

    Returns:
        Tuple of (output_shapes_dict, max_abs_diff_dict).
    """
    onnx, ort = _require_onnx_deps()
    path = Path(onnx_path)

    onnx_model = onnx.load(str(path))
    onnx.checker.check_model(onnx_model)

    h, w = (img_size, img_size) if isinstance(img_size, int) else (img_size[0], img_size[1])
    torch_device = torch.device(device)

    was_training = model.training
    model.eval()
    model.to(torch_device)

    test_input = torch.randn(batch_size, 3, h, w, device=torch_device)
    try:
        with torch.no_grad():
            pt_boxes, pt_scores = model.forward_export(test_input)
    finally:
        model.train(was_training)

    pt_outputs = {
        "boxes": pt_boxes.detach().cpu().numpy(),
        "scores": pt_scores.detach().cpu().numpy(),
    }

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    ort_raw = session.run(
        ["boxes", "scores"],
        {"images": test_input.detach().cpu().numpy()},
    )
    ort_outputs = {"boxes": ort_raw[0], "scores": ort_raw[1]}

    output_shapes: Dict[str, Tuple[int, ...]] = {}
    max_abs_diff: Dict[str, float] = {}
    for name in ("boxes", "scores"):
        pt_arr = pt_outputs[name]
        ort_arr = ort_outputs[name]
        if pt_arr.shape != ort_arr.shape:
            raise AssertionError(
                f"ONNX output '{name}' shape mismatch: PyTorch={pt_arr.shape}, ORT={ort_arr.shape}"
            )
        diff = float(np.max(np.abs(pt_arr - ort_arr)))
        output_shapes[name] = tuple(ort_arr.shape)
        max_abs_diff[name] = diff
        if not np.allclose(pt_arr, ort_arr, rtol=rtol, atol=atol):
            raise AssertionError(
                f"ONNX parity check failed for '{name}': max_abs_diff={diff:.6g} "
                f"(atol={atol}, rtol={rtol})"
            )

    return output_shapes, max_abs_diff


def build_export_parser(family: str, default_img_size: int = 640) -> argparse.ArgumentParser:
    """Create a standard CLI parser for a detector family's ONNX export launcher."""
    parser = argparse.ArgumentParser(description=f"LucidDet {family.upper()} ONNX Export")
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Path to checkpoint (.pth or .safetensors); omit for random-init export",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help=f"Output ONNX path (default: outputs/{family}_<arch>.onnx)",
    )
    parser.add_argument(
        "--arch",
        type=str,
        default=None,
        help="Model scale (default: checkpoint meta or family default)",
    )
    parser.add_argument(
        "--num-classes",
        type=int,
        default=None,
        help="Number of foreground classes (default: checkpoint meta or 80)",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=None,
        help=f"Square input resolution in pixels (default: checkpoint meta or {default_img_size})",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Batch size for dummy tracing input (default: 1)",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=17,
        help="ONNX opset version (default: 17)",
    )
    parser.add_argument(
        "--dynamic",
        action="store_true",
        help="Export with dynamic batch, height, and width axes",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device used for export tracing ('cpu' or 'cuda', default: 'cpu')",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip onnx.checker and ONNXRuntime numerical parity verification",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=1e-2,
        help="Absolute tolerance for ONNXRuntime parity check (default: 1e-2)",
    )
    return parser


def run_family_export(
    family: str,
    default_img_size: int = 640,
    default_arch: Optional[str] = None,
    argv: Optional[Sequence[str]] = None,
) -> ExportResult:
    """Parse CLI args, construct detector, load weights, export ONNX, and verify parity."""
    parser = build_export_parser(family=family, default_img_size=default_img_size)
    args = parser.parse_args(list(argv) if argv is not None else None)
    device = torch.device(args.device)

    state_dict: Optional[Dict[str, Any]] = None
    hints: Dict[str, Any] = {}
    if args.weights is not None:
        state_dict, hints = _read_checkpoint_hints(Path(args.weights), device)

    arch_arg = args.arch or hints.get("arch") or default_arch
    num_classes = args.num_classes if args.num_classes is not None else hints.get("num_classes", 80)
    img_size = (
        args.img_size if args.img_size is not None else hints.get("img_size", default_img_size)
    )

    model_kwargs: Dict[str, Any] = {"num_classes": num_classes}
    if arch_arg is not None:
        model_kwargs["arch"] = arch_arg

    model = build_detector(family, **model_kwargs).to(device)
    arch = str(getattr(model, "arch", arch_arg or "default"))
    if state_dict is not None:
        if family == "nanodet_plus":
            incompatible = model.load_state_dict(state_dict, strict=False)
            missing = [
                k for k in incompatible.missing_keys if not k.startswith(("aux_fpn.", "aux_head."))
            ]
            if missing or incompatible.unexpected_keys:
                raise RuntimeError(
                    f"State dict mismatch for nanodet_plus: missing={missing[:5]}, "
                    f"unexpected={incompatible.unexpected_keys[:5]}"
                )
        else:
            model.load_state_dict(state_dict, strict=True)

    out_path = Path(args.out) if args.out else Path("outputs") / f"{family}_{arch}.onnx"
    exported_path = export_to_onnx(
        model=model,
        onnx_path=out_path,
        img_size=img_size,
        batch_size=args.batch_size,
        opset=args.opset,
        dynamic=args.dynamic,
        device=device,
    )

    verified = False
    output_shapes: Dict[str, Tuple[int, ...]] = {}
    max_abs_diff: Optional[Dict[str, float]] = None
    if not args.skip_verify:
        output_shapes, max_abs_diff = verify_onnx(
            onnx_path=exported_path,
            model=model,
            img_size=img_size,
            batch_size=args.batch_size,
            atol=args.atol,
            device=device,
        )
        verified = True

    print("==================================================")
    print(f"Exported {family.upper()} (arch={arch}, num_classes={num_classes})")
    print(f"ONNX path : {exported_path}")
    print(
        f"Input     : (B={args.batch_size}, 3, {img_size}, {img_size}) "
        f"| opset={args.opset} | dynamic={args.dynamic}"
    )
    if verified and max_abs_diff is not None:
        print(
            f"Verified  : OK | boxes={output_shapes['boxes']} (max_diff={max_abs_diff['boxes']:.2e}), "
            f"scores={output_shapes['scores']} (max_diff={max_abs_diff['scores']:.2e})"
        )
    else:
        print("Verified  : skipped")
    print("==================================================")

    return ExportResult(
        family=family,
        arch=arch,
        onnx_path=exported_path,
        input_shape=(args.batch_size, 3, img_size, img_size),
        output_shapes=output_shapes,
        opset=args.opset,
        dynamic=args.dynamic,
        verified=verified,
        max_abs_diff=max_abs_diff,
    )
