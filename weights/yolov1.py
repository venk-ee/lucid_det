"""
YOLOv1 weight converter plugin and model presets.
Handles legacy YOLOv1 checkpoints with darknet -> backbone.net and fcs -> head.fcs remapping.
"""

from typing import Any, Dict, Tuple

import torch

from weights.base import ModelWeightPreset
from weights.io import extract_state_dict


def convert_yolov1(raw_sd: Any, preset: ModelWeightPreset) -> Dict[str, torch.Tensor]:
    """
    Convert legacy YOLOv1 checkpoint to clean LucidDet state_dict.

    Args:
        raw_sd: Raw checkpoint dictionary.
        preset: ModelWeightPreset specifying target architecture.

    Returns:
        clean_sd: Clean state dict matching build_yolov1(num_classes=preset.num_classes).
    """
    sd = extract_state_dict(raw_sd)
    clean_sd: Dict[str, torch.Tensor] = {}

    for k, v in sd.items():
        if not isinstance(v, torch.Tensor):
            continue

        if k.startswith("module."):
            k = k[7:]

        new_k = k
        if new_k.startswith("darknet."):
            new_k = "backbone.net." + new_k[len("darknet.") :]
        new_k = new_k.replace(".batchnorm.", ".bn.")
        if new_k.startswith("fcs."):
            new_k = "head.fcs." + new_k[len("fcs.") :]

        clean_sd[new_k] = v

    return clean_sd


PRESETS: Tuple[ModelWeightPreset, ...] = (
    ModelWeightPreset(
        name="yolov1_voc",
        family="yolov1",
        arch="darknet24",
        builder_fn="build_yolov1",
        num_classes=20,
        url=None,
        cache_hints=(
            "/mnt/ken/proj/vision_lib/YoloV1/yolov1_voc.pth",
            "/mnt/ken/proj/vision_lib/YoloV1/best.pth",
            "checkpoints/yolov1_voc.pth",
        ),
        color_space="RGB",
        mean=(123.675, 116.28, 103.53),
        std=(58.395, 57.12, 57.375),
        input_size=(448, 448),
        description="YOLOv1 Darknet24 trained on Pascal VOC (20 classes)",
    ),
)
