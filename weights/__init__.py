"""
LucidDet Model Weights and Checkpoint Converter System.
"""

from typing import Any, Callable, Dict, List

import torch

from weights.base import (
    CheckpointEnvelope,
    ConversionReport,
    ModelWeightPreset,
)
from weights.nanodet_plus import PRESETS as NANODET_PLUS_PRESETS
from weights.nanodet_plus import convert_nanodet_plus
from weights.rtmdet import PRESETS as RTM_PRESETS
from weights.rtmdet import convert_rtmdet
from weights.yolov1 import PRESETS as YOLOV1_PRESETS
from weights.yolov1 import convert_yolov1
from weights.yolox import PRESETS as YOLOX_PRESETS
from weights.yolox import convert_yolox

ConverterFn = Callable[[Dict[str, Any], ModelWeightPreset], Dict[str, torch.Tensor]]

WEIGHT_CONVERTERS: Dict[str, ConverterFn] = {
    "nanodet_plus": convert_nanodet_plus,
    "rtmdet": convert_rtmdet,
    "yolov1": convert_yolov1,
    "yolox": convert_yolox,
}

WEIGHT_PRESETS: Dict[str, ModelWeightPreset] = {
    preset.name.lower(): preset for preset in (*RTM_PRESETS, *YOLOV1_PRESETS, *YOLOX_PRESETS)
}


def get_converter(family: str) -> ConverterFn:
    """Retrieve converter function for a model family."""
    key = family.lower()
    if key not in WEIGHT_CONVERTERS:
        raise KeyError(
            f"Weight converter for family '{family}' is not registered. "
            f"Available: {list(WEIGHT_CONVERTERS)}"
        )
    return WEIGHT_CONVERTERS[key]


def get_preset(name: str) -> ModelWeightPreset:
    """Retrieve ModelWeightPreset by name."""
    key = name.lower()
    if key not in WEIGHT_PRESETS:
        raise KeyError(
            f"Model preset '{name}' is not registered. Available: {list(WEIGHT_PRESETS)}"
        )
    return WEIGHT_PRESETS[key]


def list_presets() -> List[ModelWeightPreset]:
    """Return all registered presets sorted by name."""
    return sorted(WEIGHT_PRESETS.values(), key=lambda p: p.name)


__all__ = [
    "ModelWeightPreset",
    "CheckpointEnvelope",
    "ConversionReport",
    "WEIGHT_CONVERTERS",
    "WEIGHT_PRESETS",
    "get_converter",
    "get_preset",
    "list_presets",
]
