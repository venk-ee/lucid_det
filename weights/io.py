"""Checkpoint file I/O helpers supporting `.pth`/`.pt` and `.safetensors`."""

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Union

import torch

try:
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
except ImportError:
    safe_open = None
    load_file = None
    save_file = None


def load_checkpoint_file(
    checkpoint_path: Union[str, Path],
    map_location: Union[str, torch.device] = "cpu",
    weights_only: bool = True,
) -> Any:
    """Load a `.pth`/`.pt` or `.safetensors` checkpoint file."""
    path = Path(checkpoint_path)
    if path.suffix.lower() != ".safetensors":
        return torch.load(path, map_location=map_location, weights_only=weights_only)

    if safe_open is None or load_file is None:
        raise ImportError(
            "Install 'safetensors' to load .safetensors checkpoints: pip install safetensors"
        )

    device = str(map_location) if isinstance(map_location, torch.device) else map_location
    state_dict = load_file(str(path), device=device)
    with safe_open(str(path), framework="pt", device=device) as f:
        raw_meta = f.metadata() or {}
    meta: Dict[str, Any] = json.loads(raw_meta["meta"]) if "meta" in raw_meta else {}
    return {"model": state_dict, "meta": meta} if meta else state_dict


def save_checkpoint_file(
    state_dict: Dict[str, torch.Tensor],
    checkpoint_path: Union[str, Path],
    meta: Optional[Dict[str, Any]] = None,
) -> None:
    """Atomically save a `.pth`/`.pt` or `.safetensors` checkpoint file."""
    path = Path(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")

    if path.suffix.lower() == ".safetensors":
        if save_file is None:
            raise ImportError(
                "Install 'safetensors' to save .safetensors checkpoints: pip install safetensors"
            )
        contiguous_sd = {k: v.detach().clone().contiguous() for k, v in state_dict.items()}
        metadata = {"format": "luciddet-1.0"}
        if meta:
            metadata["meta"] = json.dumps(meta)
        save_file(contiguous_sd, str(tmp_path), metadata=metadata)
    else:
        payload: Dict[str, Any] = {"model": state_dict}
        if meta is not None:
            payload["meta"] = meta
        torch.save(payload, tmp_path)

    os.replace(tmp_path, path)


def extract_state_dict(raw_sd: Any) -> Any:
    """Extract raw tensor state dict from common checkpoint wrapper formats."""
    if not isinstance(raw_sd, dict):
        return raw_sd
    if "state_dict" in raw_sd:
        return raw_sd["state_dict"]
    if "model" in raw_sd:
        return raw_sd["model"]
    if "ema" in raw_sd:
        ema_data = raw_sd["ema"]
        return ema_data.get("ema", ema_data) if isinstance(ema_data, dict) else ema_data
    return raw_sd
