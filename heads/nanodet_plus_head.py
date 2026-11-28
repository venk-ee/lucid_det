"""
NanoDetPlusHead: Depthwise separable anchor-free detection head with DFL Integral projection.
"""

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from backbones.common import DepthwiseSeparableConv
from core.outputs import DetectionOutput


@dataclass
class NanoDetPlusOutput(DetectionOutput):
    """
    Extended DetectionOutput carrying raw DFL distribution logits and optional
    training-only AGM auxiliary outputs while preserving full DetectionOutput compatibility.
    """

    pred_dist: Optional[torch.Tensor] = None
    aux_outputs: Optional[Dict[str, Any]] = None


class Integral(nn.Module):
    """
    Integral layer converting discrete DFL bin logits (..., 4 * (reg_max + 1))
    into continuous (..., 4) ltrb distances via softmax expectation.
    """

    def __init__(self, reg_max: int = 7) -> None:
        super().__init__()
        self.reg_max = reg_max
        self.register_buffer(
            "project",
            torch.linspace(0, self.reg_max, self.reg_max + 1, dtype=torch.float32),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape[:-1]
        probs = F.softmax(x.reshape(*shape, 4, self.reg_max + 1).float(), dim=-1)
        return F.linear(probs, self.project.to(dtype=probs.dtype)).to(dtype=x.dtype)


class NanoDetPlusHead(nn.Module):
    """
    NanoDet-Plus anchor-free detection head.

    Predicts unified classification logits and DFL bounding box distributions
    per pyramid level, then decodes absolute pixel xyxy boxes via Integral(reg_max).

    Args:
        num_classes: Number of foreground classes.
        in_channels: Input channel count from neck (single int or per-level sequence).
        feat_channels: Hidden feature channels inside head conv stacks.
        stacked_convs: Number of depthwise separable conv layers per level.
        strides: Feature pyramid strides (default: (8, 16, 32, 64)).
        reg_max: Maximum discrete DFL bin index (default: 7 -> 8 bins per side).
        kernel_size: Depthwise conv kernel size (default: 5).
        activation: Activation name ('LeakyReLU', 'ReLU', 'SiLU').
    """

    def __init__(
        self,
        num_classes: int = 80,
        in_channels: Union[int, Sequence[int]] = 96,
        feat_channels: int = 96,
        stacked_convs: int = 2,
        strides: Sequence[int] = (8, 16, 32, 64),
        reg_max: int = 7,
        kernel_size: int = 5,
        activation: str = "LeakyReLU",
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.feat_channels = feat_channels
        self.stacked_convs = stacked_convs
        self.strides = tuple(strides)
        self.reg_max = reg_max
        self.reg_channels = 4 * (reg_max + 1)

        if isinstance(in_channels, int):
            self.in_channels: Tuple[int, ...] = (in_channels,) * len(self.strides)
        else:
            self.in_channels = tuple(in_channels)
            if len(self.in_channels) != len(self.strides):
                raise ValueError(
                    f"in_channels length ({len(self.in_channels)}) must match "
                    f"strides length ({len(self.strides)})."
                )

        self.cls_convs = nn.ModuleList()
        self.gfl_cls = nn.ModuleList()
        for c_in in self.in_channels:
            convs = nn.Sequential(
                *[
                    DepthwiseSeparableConv(
                        c_in if idx == 0 else feat_channels,
                        feat_channels,
                        kernel_size=kernel_size,
                        act_type=activation,
                        bn_momentum=0.1,
                        bn_eps=1e-5,
                    )
                    for idx in range(stacked_convs)
                ]
            )
            self.cls_convs.append(convs)
            self.gfl_cls.append(
                nn.Conv2d(
                    feat_channels if stacked_convs > 0 else c_in,
                    self.num_classes + self.reg_channels,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                    bias=True,
                )
            )

        self.distribution_project = Integral(reg_max=reg_max)
        self._init_weights()

    def _init_weights(self) -> None:
        bias_cls = -math.log((1.0 - 0.01) / 0.01)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
        for pred_conv in self.gfl_cls:
            if pred_conv.bias is not None:
                nn.init.constant_(pred_conv.bias[: self.num_classes], bias_cls)

    @staticmethod
    def _make_grid_priors(
        feat_shapes: List[Tuple[int, int]],
        strides: Tuple[int, ...],
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        centers_list: List[torch.Tensor] = []
        strides_list: List[torch.Tensor] = []
        for (h, w), stride in zip(feat_shapes, strides):
            shift_x = (torch.arange(w, device=device, dtype=dtype) + 0.5) * stride
            shift_y = (torch.arange(h, device=device, dtype=dtype) + 0.5) * stride
            grid_y, grid_x = torch.meshgrid(shift_y, shift_x, indexing="ij")
            centers = torch.stack((grid_x.reshape(-1), grid_y.reshape(-1)), dim=-1)
            centers_list.append(centers)
            strides_list.append(torch.full((h * w, 1), float(stride), device=device, dtype=dtype))
        return torch.cat(centers_list, dim=0), torch.cat(strides_list, dim=0)

    def forward(self, feats: Sequence[torch.Tensor]) -> NanoDetPlusOutput:
        if len(feats) != len(self.strides):
            raise ValueError(f"Expected {len(self.strides)} feature maps, got {len(feats)}.")

        cls_preds: List[torch.Tensor] = []
        dist_preds: List[torch.Tensor] = []
        feat_shapes: List[Tuple[int, int]] = []

        for feat, cls_conv, pred_conv in zip(feats, self.cls_convs, self.gfl_cls):
            b, _, h, w = feat.shape
            feat_shapes.append((h, w))
            out = pred_conv(cls_conv(feat))
            out = out.permute(0, 2, 3, 1).reshape(b, h * w, self.num_classes + self.reg_channels)
            cls_preds.append(out[..., : self.num_classes])
            dist_preds.append(out[..., self.num_classes :])

        pred_cls = torch.cat(cls_preds, dim=1)
        pred_dist = torch.cat(dist_preds, dim=1)

        anchor_centers, anchor_strides = self._make_grid_priors(
            feat_shapes, self.strides, device=pred_cls.device, dtype=pred_cls.dtype
        )

        ltrb = self.distribution_project(pred_dist) * anchor_strides.unsqueeze(0)
        x1y1 = anchor_centers.unsqueeze(0) - ltrb[..., :2]
        x2y2 = anchor_centers.unsqueeze(0) + ltrb[..., 2:]
        pred_boxes = torch.cat((x1y1, x2y2), dim=-1)

        return NanoDetPlusOutput(
            pred_cls=pred_cls,
            pred_boxes=pred_boxes,
            anchor_centers=anchor_centers,
            anchor_strides=anchor_strides,
            pred_dist=pred_dist,
        )
