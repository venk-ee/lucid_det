"""
GhostPAN neck for NanoDet-Plus.
Lightweight top-down + bottom-up feature pyramid using GhostBlocks and depthwise downsampling.
"""

import math
from functools import partial
from typing import Callable, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from backbones.common import ConvModule, DepthwiseSeparableConv


def _conv_bn_act(
    in_channels: int,
    out_channels: int,
    kernel_size: int = 1,
    stride: int = 1,
    padding: int = 0,
    groups: int = 1,
    act_layer: Callable[[], nn.Module] = partial(nn.LeakyReLU, 0.1, inplace=True),
    act: bool = True,
) -> ConvModule:
    return ConvModule(
        in_channels,
        out_channels,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        groups=groups,
        act=act,
        act_layer=act_layer,
        bn_momentum=0.1,
        bn_eps=1e-5,
    )


def _dw_conv(
    in_channels: int,
    out_channels: int,
    kernel_size: int = 5,
    stride: int = 1,
    act_layer: Callable[[], nn.Module] = partial(nn.LeakyReLU, 0.1, inplace=True),
) -> DepthwiseSeparableConv:
    return DepthwiseSeparableConv(
        in_channels,
        out_channels,
        kernel_size=kernel_size,
        stride=stride,
        act_layer=act_layer,
        bn_momentum=0.1,
        bn_eps=1e-5,
    )


class GhostModule(nn.Module):
    """Ghost module: primary intrinsic conv + cheap depthwise linear transformation."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 1,
        ratio: int = 2,
        dw_size: int = 3,
        stride: int = 1,
        act_layer: Callable[[], nn.Module] = partial(nn.LeakyReLU, 0.1, inplace=True),
        act: bool = True,
    ) -> None:
        super().__init__()
        self.out_channels = out_channels
        init_channels = math.ceil(out_channels / ratio)
        new_channels = init_channels * (ratio - 1)

        self.primary_conv = _conv_bn_act(
            in_channels,
            init_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=kernel_size // 2,
            act_layer=act_layer,
            act=act,
        )
        self.cheap_operation = _conv_bn_act(
            init_channels,
            new_channels,
            kernel_size=dw_size,
            stride=1,
            padding=dw_size // 2,
            groups=init_channels,
            act_layer=act_layer,
            act=act,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.primary_conv(x)
        x2 = self.cheap_operation(x1)
        out = torch.cat([x1, x2], dim=1)
        return out[:, : self.out_channels, :, :]


class GhostBottleneck(nn.Module):
    """Ghost bottleneck with optional stride-2 depthwise downsampling."""

    def __init__(
        self,
        in_channels: int,
        mid_channels: int,
        out_channels: int,
        dw_kernel_size: int = 3,
        stride: int = 1,
        act_layer: Callable[[], nn.Module] = partial(nn.LeakyReLU, 0.1, inplace=True),
    ) -> None:
        super().__init__()
        self.stride = stride
        self.ghost1 = GhostModule(in_channels, mid_channels, act_layer=act_layer, act=True)

        if stride > 1:
            self.conv_dw = _conv_bn_act(
                mid_channels,
                mid_channels,
                kernel_size=dw_kernel_size,
                stride=stride,
                padding=(dw_kernel_size - 1) // 2,
                groups=mid_channels,
                act=False,
            )
        else:
            self.conv_dw = nn.Identity()

        self.ghost2 = GhostModule(mid_channels, out_channels, act_layer=act_layer, act=False)

        if in_channels == out_channels and stride == 1:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                _conv_bn_act(
                    in_channels,
                    in_channels,
                    kernel_size=dw_kernel_size,
                    stride=stride,
                    padding=(dw_kernel_size - 1) // 2,
                    groups=in_channels,
                    act=False,
                ),
                _conv_bn_act(
                    in_channels, out_channels, kernel_size=1, stride=1, padding=0, act=False
                ),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.ghost1(x)
        x = self.conv_dw(x)
        x = self.ghost2(x)
        return x + self.shortcut(residual)


class GhostBlocks(nn.Module):
    """Stack of GhostBottlenecks used in GhostPAN fusion stages."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        expand: int = 1,
        kernel_size: int = 5,
        num_blocks: int = 1,
        use_res: bool = False,
        act_layer: Callable[[], nn.Module] = partial(nn.LeakyReLU, 0.1, inplace=True),
    ) -> None:
        super().__init__()
        self.use_res = use_res and (in_channels == out_channels)
        self.reduce_conv = (
            _conv_bn_act(in_channels, out_channels, kernel_size=1, act_layer=act_layer)
            if in_channels != out_channels
            else nn.Identity()
        )
        blocks = [
            GhostBottleneck(
                out_channels,
                int(out_channels * expand),
                out_channels,
                dw_kernel_size=kernel_size,
                stride=1,
                act_layer=act_layer,
            )
            for _ in range(num_blocks)
        ]
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.blocks(self.reduce_conv(x))
        if self.use_res:
            out = out + x
        return out


class GhostPAN(nn.Module):
    """
    Path Aggregation Network using GhostBlocks and depthwise downsampling.

    Args:
        in_channels: Input channel counts per backbone stage (e.g. [116, 232, 464]).
        out_channels: Unified output channel count across all pyramid levels.
        num_csp_blocks: Number of GhostBottleneck blocks per fusion node.
        kernel_size: Depthwise kernel size inside GhostBlocks and downsamples.
        expand: Expansion factor inside GhostBottlenecks.
        num_extra_level: Number of extra stride-2 levels appended after PAN (default: 1 -> P6).
        act_layer: Zero-argument callable creating an activation module.
    """

    def __init__(
        self,
        in_channels: Sequence[int],
        out_channels: int = 96,
        num_csp_blocks: int = 1,
        kernel_size: int = 5,
        expand: int = 1,
        num_extra_level: int = 1,
        act_layer: Callable[[], nn.Module] = partial(nn.LeakyReLU, 0.1, inplace=True),
        in_strides: Sequence[int] = (8, 16, 32),
    ) -> None:
        super().__init__()
        self.in_channels = list(in_channels)
        self.out_channels = out_channels
        self.num_extra_level = num_extra_level

        strides = list(in_strides)
        for _ in range(num_extra_level):
            strides.append(strides[-1] * 2)
        self.strides: Tuple[int, ...] = tuple(strides)

        self.reduce_layers = nn.ModuleList(
            [
                _conv_bn_act(c, out_channels, kernel_size=1, act_layer=act_layer)
                for c in self.in_channels
            ]
        )

        self.top_down_blocks = nn.ModuleList(
            [
                GhostBlocks(
                    out_channels * 2,
                    out_channels,
                    expand=expand,
                    kernel_size=kernel_size,
                    num_blocks=num_csp_blocks,
                    use_res=False,
                    act_layer=act_layer,
                )
                for _ in range(len(self.in_channels) - 1, 0, -1)
            ]
        )

        self.downsamples = nn.ModuleList(
            [
                _dw_conv(
                    out_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    stride=2,
                    act_layer=act_layer,
                )
                for _ in range(len(self.in_channels) - 1)
            ]
        )

        self.bottom_up_blocks = nn.ModuleList(
            [
                GhostBlocks(
                    out_channels * 2,
                    out_channels,
                    expand=expand,
                    kernel_size=kernel_size,
                    num_blocks=num_csp_blocks,
                    use_res=False,
                    act_layer=act_layer,
                )
                for _ in range(len(self.in_channels) - 1)
            ]
        )

        self.extra_lvl_in_conv = nn.ModuleList()
        self.extra_lvl_out_conv = nn.ModuleList()
        for i in range(num_extra_level):
            in_c = self.in_channels[-1] if i == 0 else out_channels
            self.extra_lvl_in_conv.append(
                _dw_conv(
                    in_c,
                    out_channels,
                    kernel_size=kernel_size,
                    stride=2,
                    act_layer=act_layer,
                )
            )
            self.extra_lvl_out_conv.append(
                _dw_conv(
                    out_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    stride=2,
                    act_layer=act_layer,
                )
            )

    def forward(self, inputs: Sequence[torch.Tensor]) -> List[torch.Tensor]:
        if len(inputs) != len(self.in_channels):
            raise ValueError(f"Expected {len(self.in_channels)} feature maps, got {len(inputs)}.")

        reduced = [reduce_conv(feat) for reduce_conv, feat in zip(self.reduce_layers, inputs)]

        inner_outs: List[torch.Tensor] = [reduced[-1]]
        for idx, td_block in enumerate(self.top_down_blocks):
            feat_high = inner_outs[0]
            feat_low = reduced[len(self.in_channels) - 2 - idx]
            upsampled = F.interpolate(
                feat_high, size=feat_low.shape[-2:], mode="bilinear", align_corners=False
            )
            inner_outs.insert(0, td_block(torch.cat([upsampled, feat_low], dim=1)))

        outs: List[torch.Tensor] = [inner_outs[0]]
        for idx, (downsample, bu_block) in enumerate(zip(self.downsamples, self.bottom_up_blocks)):
            feat_low = outs[-1]
            feat_high = inner_outs[idx + 1]
            downsampled = downsample(feat_low)
            outs.append(bu_block(torch.cat([downsampled, feat_high], dim=1)))

        extra_in = inputs[-1]
        for in_conv, out_conv in zip(self.extra_lvl_in_conv, self.extra_lvl_out_conv):
            extra_in = in_conv(extra_in)
            outs.append(extra_in + out_conv(outs[-1]))

        return outs
