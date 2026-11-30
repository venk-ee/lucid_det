"""
Model prediction outputs schema and container classes (dataclass contract).
"""

from dataclasses import dataclass, fields
from typing import Any, Dict, List, Optional, Tuple

import torch


@dataclass
class DetectionOutput:
    """
    Standard output contract for single-stage anchor-free detectors.
    Compatible with dictionary indexing and attribute access.

    Attributes:
        pred_cls: (B, A, num_classes) tensor of classification logits or scores.
        pred_boxes: (B, A, 4) tensor of predicted bounding boxes in xyxy format.
        anchor_centers: (A, 2) tensor of anchor/prior center points (cx, cy).
        anchor_strides: (A, 1) or (A,) tensor of feature grid downsampling strides.
        detections: Optional list of per-image detection dicts containing post-NMS results
            with keys 'boxes' (N, 4), 'scores' (N,), and 'labels' (N,).
    """

    pred_cls: torch.Tensor
    pred_boxes: torch.Tensor
    anchor_centers: torch.Tensor
    anchor_strides: torch.Tensor
    detections: Optional[List[Dict[str, torch.Tensor]]] = None

    def __getitem__(self, k: str) -> Any:
        return getattr(self, k)

    def __setitem__(self, k: str, v: Any) -> None:
        setattr(self, k, v)

    def __contains__(self, k: str) -> bool:
        return hasattr(self, k)

    def __iter__(self):
        return iter(self.keys())

    def __len__(self) -> int:
        return len(self.keys())

    def get(self, k: str, default: Any = None) -> Any:
        return getattr(self, k, default)

    def keys(self) -> List[str]:
        return [f.name for f in fields(self) if getattr(self, f.name) is not None]

    def values(self) -> List[Any]:
        return [getattr(self, f.name) for f in fields(self) if getattr(self, f.name) is not None]

    def items(self) -> List[Tuple[str, Any]]:
        return [
            (f.name, getattr(self, f.name))
            for f in fields(self)
            if getattr(self, f.name) is not None
        ]


@dataclass
class NanoDetPlusOutput(DetectionOutput):
    """
    Extended DetectionOutput carrying raw DFL distribution logits and optional
    training-only AGM auxiliary outputs while preserving full DetectionOutput compatibility.
    """

    pred_dist: Optional[torch.Tensor] = None
    aux_outputs: Optional[Dict[str, Any]] = None
