"""Dataclass-based weight converter and preset registry."""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List

import torch

from weights.base import ModelWeightPreset

ConverterFn = Callable[[Dict[str, Any], ModelWeightPreset], Dict[str, torch.Tensor]]


@dataclass
class WeightRegistry:
    """Explicit, alterable registry of weight converters and model presets."""

    converters: Dict[str, ConverterFn] = field(default_factory=dict)
    presets: Dict[str, ModelWeightPreset] = field(default_factory=dict)

    def register_converter(self, family: str, fn: ConverterFn) -> None:
        """Register or override a converter for a model family."""
        self.converters[family.lower()] = fn

    def register_preset(self, preset: ModelWeightPreset) -> None:
        """Register or override a model weight preset."""
        self.presets[preset.name.lower()] = preset

    def get_converter(self, family: str) -> ConverterFn:
        """Retrieve converter function for a model family."""
        key = family.lower()
        if key not in self.converters:
            raise KeyError(
                f"Weight converter for family '{family}' is not registered. "
                f"Available converters: {list(self.converters.keys())}"
            )
        return self.converters[key]

    def get_preset(self, name: str) -> ModelWeightPreset:
        """Retrieve ModelWeightPreset by name."""
        key = name.lower()
        if key not in self.presets:
            raise KeyError(
                f"Model preset '{name}' is not registered. "
                f"Available presets: {list(self.presets.keys())}"
            )
        return self.presets[key]

    def list_presets(self) -> List[ModelWeightPreset]:
        """Return all registered presets sorted by name."""
        return sorted(self.presets.values(), key=lambda p: p.name)
