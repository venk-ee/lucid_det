"""
YOLOX weight converter plugin and model presets.
Handles official Megvii YOLOX checkpoints with prefix stripping,
PAFPN neck key remapping, and Focus -> Conv 6x6 spatial weight reshaping:
    w = focus_weight.view(c_out, 3, 2, 2, 3, 3).permute(0, 1, 4, 2, 5, 3).reshape(c_out, 3, 6, 6)
"""

from typing import Any, Dict, List, Tuple

import torch

from weights.base import ModelWeightPreset
from weights.io import extract_state_dict

_YOLOX_NECK_PREFIXES: Tuple[Tuple[str, str], ...] = (
    ("backbone.lateral_conv0.", "neck.lateral_conv0."),
    ("backbone.C3_p4.", "neck.top_down_csp0."),
    ("backbone.reduce_conv1.", "neck.lateral_conv1."),
    ("backbone.C3_p3.", "neck.top_down_csp1."),
    ("backbone.bu_conv2.", "neck.downsample0."),
    ("backbone.C3_n3.", "neck.bottom_up_csp0."),
    ("backbone.bu_conv1.", "neck.downsample1."),
    ("backbone.C3_n4.", "neck.bottom_up_csp1."),
)

_YOLOX_DIRECT_TOKENS: Dict[str, str] = {
    "m": "blocks",
    "conv3": "final_conv",
}

_YOLOX_CSP_CONV_TOKENS: Dict[str, str] = {
    "conv1": "main_conv",
    "conv2": "short_conv",
}


def _is_standard_conv_parent(parts: List[str], idx: int) -> bool:
    """Return True for SPPF (`dark5.1`) and DarknetBottleneck (`blocks.<idx>`) parents."""
    if idx < 2:
        return False
    grandparent, parent = parts[idx - 2], parts[idx - 1]
    return (grandparent == "dark5" and parent == "1") or (
        grandparent == "blocks" and parent.isdigit()
    )


def translate_yolox_key(k: str) -> str:
    """Translate Megvii YOLOX key to LucidDet naming convention."""
    new_k = k.removeprefix("module.")
    if new_k.startswith("backbone.backbone."):
        new_k = "backbone." + new_k.removeprefix("backbone.backbone.")

    for old_pfx, new_pfx in _YOLOX_NECK_PREFIXES:
        if new_k.startswith(old_pfx):
            new_k = new_pfx + new_k[len(old_pfx) :]
            break

    parts = new_k.split(".")
    for idx, token in enumerate(parts):
        if token in _YOLOX_DIRECT_TOKENS:
            parts[idx] = _YOLOX_DIRECT_TOKENS[token]
            continue
        if token in _YOLOX_CSP_CONV_TOKENS and not _is_standard_conv_parent(parts, idx):
            parts[idx] = _YOLOX_CSP_CONV_TOKENS[token]

    return ".".join(parts)


def convert_yolox(raw_sd: Any, preset: ModelWeightPreset) -> Dict[str, torch.Tensor]:
    """
    Convert official Megvii YOLOX or native YOLOX checkpoint to clean LucidDet state_dict.

    Args:
        raw_sd: Raw checkpoint dictionary.
        preset: ModelWeightPreset specifying target architecture.

    Returns:
        clean_sd: Clean state dict matching build_yolox(arch=preset.arch, num_classes=preset.num_classes).
    """
    sd = extract_state_dict(raw_sd)

    clean_sd: Dict[str, torch.Tensor] = {}

    # Check for Focus layer weights to reshape into Conv 6x6
    focus_weight_key = None
    for k in sd:
        if (
            "stem.conv.conv.weight" in k
            or "stem.focus.conv.conv.weight" in k
            or "stem.focus.conv.weight" in k
        ):
            focus_weight_key = k
            break

    if focus_weight_key is not None:
        focus_w = sd[focus_weight_key]
        if focus_w.ndim == 4 and focus_w.shape[1] == 12:
            c_out = focus_w.shape[0]
            # Reshape Focus 3x3 over 4 spatial patches x 3 color channels into equivalent 6x6 conv over 3 channels
            # Megvii patch order is (0,0), (1,0), (0,1), (1,1) -> permute to (dy, dx) grid: [0, 2, 1, 3]
            w_4patches = focus_w.view(c_out, 4, 3, 3, 3)
            w_grid = w_4patches[:, [0, 2, 1, 3], :, :, :].view(c_out, 2, 2, 3, 3, 3)
            reshaped_stem_w = w_grid.permute(0, 3, 4, 1, 5, 2).reshape(c_out, 3, 6, 6)
            clean_sd["backbone.stem.conv.weight"] = reshaped_stem_w

            # Map stem batchnorm params
            base_prefix = focus_weight_key.rsplit(".conv.", 1)[0]
            if f"{base_prefix}.bn.weight" in sd:
                clean_sd["backbone.stem.bn.weight"] = sd[f"{base_prefix}.bn.weight"]
                clean_sd["backbone.stem.bn.bias"] = sd[f"{base_prefix}.bn.bias"]
                clean_sd["backbone.stem.bn.running_mean"] = sd[f"{base_prefix}.bn.running_mean"]
                clean_sd["backbone.stem.bn.running_var"] = sd[f"{base_prefix}.bn.running_var"]
                if f"{base_prefix}.bn.num_batches_tracked" in sd:
                    clean_sd["backbone.stem.bn.num_batches_tracked"] = sd[
                        f"{base_prefix}.bn.num_batches_tracked"
                    ]

    for k, v in sd.items():
        if not isinstance(v, torch.Tensor):
            continue

        # Skip focus layer since it was reshaped and loaded above
        if "stem.conv.conv." in k or "stem.conv.bn." in k or "stem.focus." in k:
            continue

        new_k = translate_yolox_key(k)
        clean_sd[new_k] = v

    return clean_sd


PRESETS: Tuple[ModelWeightPreset, ...] = (
    ModelWeightPreset(
        name="yolox_s",
        family="yolox",
        arch="s",
        builder_fn="build_yolox",
        num_classes=80,
        url="https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.pth",
        cache_hints=(
            "checkpoints/downloads/yolox_s.pth",
            "/mnt/ken/proj/vision_lib/yolo_x/yolox_s.pth",
        ),
        color_space="BGR",
        mean=(0.0, 0.0, 0.0),
        std=(1.0, 1.0, 1.0),
        input_size=(640, 640),
        description="YOLOX-s official Megvii pretrained on COCO (80 classes, 40.5 mAP)",
    ),
    ModelWeightPreset(
        name="yolox_tiny",
        family="yolox",
        arch="tiny",
        builder_fn="build_yolox",
        num_classes=80,
        url="https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.pth",
        cache_hints=(
            "checkpoints/downloads/yolox_tiny.pth",
            "/mnt/ken/proj/vision_lib/yolo_x/yolox_tiny.pth",
        ),
        color_space="BGR",
        mean=(0.0, 0.0, 0.0),
        std=(1.0, 1.0, 1.0),
        input_size=(416, 416),
        description="YOLOX-tiny official Megvii pretrained on COCO (80 classes, 32.8 mAP)",
    ),
    *(
        ModelWeightPreset(
            name=f"yolox_{_arch}",
            family="yolox",
            arch=_arch,
            builder_fn="build_yolox",
            num_classes=80,
            url=f"https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_{_arch}.pth",
            cache_hints=(f"checkpoints/downloads/yolox_{_arch}.pth",),
            color_space="BGR",
            mean=(0.0, 0.0, 0.0),
            std=(1.0, 1.0, 1.0),
            input_size=_size,
            description=_desc,
        )
        for _arch, _size, _desc in (
            ("m", (640, 640), "YOLOX-m official Megvii pretrained on COCO (80 classes)"),
            ("l", (640, 640), "YOLOX-l official Megvii pretrained on COCO (80 classes)"),
            ("x", (640, 640), "YOLOX-x official Megvii pretrained on COCO (80 classes)"),
        )
    ),
)
