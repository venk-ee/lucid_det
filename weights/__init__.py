"""
LucidDet Model Weights and Checkpoint Converter System.
Explicitly wires converters and presets into a mutable WeightRegistry dataclass.
"""

from typing import List

from weights.base import (
    CheckpointEnvelope,
    ConversionReport,
    ModelWeightPreset,
)
from weights.registry import ConverterFn, WeightRegistry
from weights.rtmdet import PRESETS as RTM_PRESETS
from weights.rtmdet import convert_rtmdet
from weights.yolov1 import PRESETS as YOLOV1_PRESETS
from weights.yolov1 import convert_yolov1
from weights.yolox import PRESETS as YOLOX_PRESETS
from weights.yolox import convert_yolox


def build_default_registry() -> WeightRegistry:
    """Create the default alterable WeightRegistry with built-in converters and presets."""
    registry = WeightRegistry(
        converters={
            "rtmdet": convert_rtmdet,
            "yolov1": convert_yolov1,
            "yolox": convert_yolox,
        }
    )
    for preset in (*RTM_PRESETS, *YOLOV1_PRESETS, *YOLOX_PRESETS):
        registry.register_preset(preset)
    return registry


DEFAULT_REGISTRY = build_default_registry()
WEIGHT_CONVERTERS = DEFAULT_REGISTRY.converters
WEIGHT_PRESETS = DEFAULT_REGISTRY.presets


def get_converter(family: str) -> ConverterFn:
    return DEFAULT_REGISTRY.get_converter(family)


def get_preset(name: str) -> ModelWeightPreset:
    return DEFAULT_REGISTRY.get_preset(name)


def list_presets() -> List[ModelWeightPreset]:
    return DEFAULT_REGISTRY.list_presets()


__all__ = [
    "ModelWeightPreset",
    "CheckpointEnvelope",
    "ConversionReport",
    "WeightRegistry",
    "DEFAULT_REGISTRY",
    "WEIGHT_CONVERTERS",
    "WEIGHT_PRESETS",
    "build_default_registry",
    "get_converter",
    "get_preset",
    "list_presets",
]
