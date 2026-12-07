"""Weight conversion utilities for NanoDet-Plus checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file as save_safetensors

from weights.io import extract_state_dict

PRESETS: dict[str, dict[str, Any]] = {
    "nanodet_plus_m_416": {
        "variant": "m",
        "num_classes": 80,
        "input_size": (416, 416),
    },
    "nanodet_plus_m_1.5x_416": {
        "variant": "m-1.5x",
        "num_classes": 80,
        "input_size": (416, 416),
    },
}

_GHOST_SUBMODULE_REPLACEMENTS = (
    (".primary_conv.0.", ".primary_conv.conv."),
    (".primary_conv.1.", ".primary_conv.bn."),
    (".cheap_operation.0.", ".cheap_operation.conv."),
    (".cheap_operation.1.", ".cheap_operation.bn."),
    (".conv_dw.0.", ".conv_dw.conv."),
    (".conv_dw.1.", ".conv_dw.bn."),
    (".shortcut.0.", ".shortcut.0.conv."),
    (".shortcut.1.", ".shortcut.0.bn."),
    (".shortcut.2.", ".shortcut.1.conv."),
    (".shortcut.3.", ".shortcut.1.bn."),
    (".depthwise.", ".dw.conv."),
    (".dwnorm.", ".dw.bn."),
    (".pointwise.", ".pw.conv."),
    (".pwnorm.", ".pw.bn."),
)


def _remap_key(key: str) -> str | None:
    if key.startswith("model."):
        key = key[6:]
    if key.startswith(("aux_fpn.", "aux_head.")):
        return None
    if key.startswith("fpn."):
        key = "neck." + key[4:]
    for old, new in _GHOST_SUBMODULE_REPLACEMENTS:
        key = key.replace(old, new)
    return key


def convert_nanodet_plus(
    src_path: str | Path,
    dst_path: str | Path,
    *,
    preset: str = "nanodet_plus_m_416",
    num_classes: int | None = None,
    strict: bool = False,
) -> Path:
    """Convert an official RangiLyu/nanodet NanoDet-Plus checkpoint to lucid_det format."""
    if preset not in PRESETS:
        raise ValueError(
            f"Unknown NanoDet-Plus preset {preset!r}. Expected one of {sorted(PRESETS)}"
        )

    from models import build_nanodet_plus

    cfg = PRESETS[preset]
    n_cls = int(num_classes if num_classes is not None else cfg["num_classes"])
    model = build_nanodet_plus(variant=cfg["variant"], num_classes=n_cls)
    model_sd = model.state_dict()

    raw_sd = extract_state_dict(torch.load(src_path, map_location="cpu", weights_only=False))
    mapped_sd: dict[str, torch.Tensor] = {}
    for raw_key, tensor in raw_sd.items():
        new_key = _remap_key(raw_key)
        if new_key is None:
            continue
        if new_key in model_sd and model_sd[new_key].shape == tensor.shape:
            mapped_sd[new_key] = tensor

    missing = [
        k for k in model_sd if k not in mapped_sd and not k.startswith(("aux_fpn.", "aux_head."))
    ]
    if strict and missing:
        raise RuntimeError(f"Missing keys during NanoDet-Plus conversion: {missing[:10]}")

    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.suffix == ".safetensors":
        save_safetensors(
            {k: v.contiguous() for k, v in mapped_sd.items()},
            str(dst),
            metadata={
                "family": "nanodet_plus",
                "preset": preset,
                "variant": cfg["variant"],
                "num_classes": str(n_cls),
                "input_size": f"{cfg['input_size'][0]}x{cfg['input_size'][1]}",
            },
        )
    else:
        torch.save(
            {
                "state_dict": mapped_sd,
                "meta": {
                    "family": "nanodet_plus",
                    "preset": preset,
                    "variant": cfg["variant"],
                    "num_classes": n_cls,
                    "input_size": list(cfg["input_size"]),
                },
            },
            dst,
        )
    return dst
