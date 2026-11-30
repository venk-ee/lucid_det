"""
ShuffleNetV2 backbone for NanoDet-Plus.
Pure PyTorch implementation with ONNX-safe channel shuffle and configurable width multipliers.
"""

from functools import partial
from typing import Callable, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn


def channel_shuffle(x: torch.Tensor, groups: int = 2) -> torch.Tensor:
    """ONNX-safe channel shuffle across `groups` channel partitions."""
    batch_size, num_channels, height, width = x.shape
    channels_per_group = num_channels // groups
    x = x.view(batch_size, groups, channels_per_group, height, width)
    x = x.transpose(1, 2).contiguous()
    return x.view(batch_size, num_channels, height, width)


class ShuffleV2Block(nn.Module):
    """
    ShuffleNetV2 inverted residual block.

    When stride == 1, input channels are split in half: one half passes as identity
    while the other undergoes 1x1 -> 3x3 DW -> 1x1 before concatenation and shuffle.
    When stride == 2, both branches process the full input and double output channels.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int,
        act_layer: Callable[[], nn.Module] = partial(nn.LeakyReLU, 0.1, inplace=True),
    ) -> None:
        super().__init__()
        if stride not in (1, 2):
            raise ValueError(f"ShuffleV2Block stride must be 1 or 2, got {stride}.")
        self.stride = stride
        branch_features = out_channels // 2
        if stride == 1 and in_channels != branch_features * 2:
            raise ValueError(
                f"For stride=1, in_channels ({in_channels}) must equal out_channels ({out_channels})."
            )

        if stride == 2:
            self.branch1 = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    in_channels,
                    kernel_size=3,
                    stride=stride,
                    padding=1,
                    groups=in_channels,
                    bias=False,
                ),
                nn.BatchNorm2d(in_channels),
                nn.Conv2d(
                    in_channels, branch_features, kernel_size=1, stride=1, padding=0, bias=False
                ),
                nn.BatchNorm2d(branch_features),
                act_layer(),
            )
        else:
            self.branch1 = nn.Identity()

        branch2_in = in_channels if stride == 2 else branch_features
        self.branch2 = nn.Sequential(
            nn.Conv2d(branch2_in, branch_features, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(branch_features),
            act_layer(),
            nn.Conv2d(
                branch_features,
                branch_features,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=branch_features,
                bias=False,
            ),
            nn.BatchNorm2d(branch_features),
            nn.Conv2d(
                branch_features, branch_features, kernel_size=1, stride=1, padding=0, bias=False
            ),
            nn.BatchNorm2d(branch_features),
            act_layer(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.stride == 1:
            x1, x2 = x.chunk(2, dim=1)
            out = torch.cat((x1, self.branch2(x2)), dim=1)
        else:
            out = torch.cat((self.branch1(x), self.branch2(x)), dim=1)
        return channel_shuffle(out, groups=2)


class ShuffleNetV2(nn.Module):
    """
    ShuffleNetV2 detection backbone returning multi-scale feature maps.

    Args:
        arch: Width multiplier preset ('0.5x', '1.0x', '1.5x', '2.0x').
        out_stages: 1-based stage indices to output (default: (2, 3, 4) -> strides (8, 16, 32)).
        act_layer: Zero-argument callable creating an activation module.
        frozen_stages: Number of stages to freeze (-1 freezes nothing, 0 freezes stem).
    """

    ARCH_SETTINGS: Dict[str, List[int]] = {
        "0.5x": [24, 48, 96, 192, 1024],
        "1.0x": [24, 116, 232, 464, 1024],
        "1.5x": [24, 176, 352, 704, 1024],
        "2.0x": [24, 244, 488, 976, 2048],
    }

    def __init__(
        self,
        arch: str = "1.0x",
        out_stages: Sequence[int] = (2, 3, 4),
        act_layer: Callable[[], nn.Module] = partial(nn.LeakyReLU, 0.1, inplace=True),
        frozen_stages: int = -1,
    ) -> None:
        super().__init__()
        if arch not in self.ARCH_SETTINGS:
            raise ValueError(
                f"Unknown ShuffleNetV2 arch '{arch}'. Available: {sorted(self.ARCH_SETTINGS.keys())}"
            )
        out_stages_tuple = tuple(out_stages)
        if (
            not out_stages_tuple
            or not set(out_stages_tuple).issubset({2, 3, 4})
            or tuple(sorted(set(out_stages_tuple))) != out_stages_tuple
        ):
            raise ValueError(
                f"out_stages must be a non-empty strictly increasing subset of (2, 3, 4), got {out_stages}"
            )

        self.arch = arch
        self.out_stages = out_stages_tuple
        self.frozen_stages = frozen_stages

        stage_repeats = [4, 8, 4]
        stage_out_channels = self.ARCH_SETTINGS[arch]

        in_channels = stage_out_channels[0]
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, in_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            act_layer(),
        )
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.stage2 = self._make_stage(
            in_channels, stage_out_channels[1], stage_repeats[0], act_layer
        )
        self.stage3 = self._make_stage(
            stage_out_channels[1], stage_out_channels[2], stage_repeats[1], act_layer
        )
        self.stage4 = self._make_stage(
            stage_out_channels[2], stage_out_channels[3], stage_repeats[2], act_layer
        )

        all_channels = {
            2: stage_out_channels[1],
            3: stage_out_channels[2],
            4: stage_out_channels[3],
        }
        all_strides = {2: 8, 3: 16, 4: 32}
        self.out_channels: Tuple[int, ...] = tuple(all_channels[s] for s in self.out_stages)
        self.strides: Tuple[int, ...] = tuple(all_strides[s] for s in self.out_stages)

        self._init_weights()
        self._freeze_stages()

    @staticmethod
    def _make_stage(
        in_channels: int,
        out_channels: int,
        repeats: int,
        act_layer: Callable[[], nn.Module],
    ) -> nn.Sequential:
        layers: List[nn.Module] = [
            ShuffleV2Block(in_channels, out_channels, stride=2, act_layer=act_layer)
        ]
        for _ in range(repeats - 1):
            layers.append(ShuffleV2Block(out_channels, out_channels, stride=1, act_layer=act_layer))
        return nn.Sequential(*layers)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                # Small non-zero BN bias matches ShuffleNetV2/NanoDet init for early gradient flow.
                nn.init.constant_(m.bias, 0.0001)

    def _freeze_stages(self) -> None:
        if self.frozen_stages >= 0:
            self.conv1.eval()
            for param in self.conv1.parameters():
                param.requires_grad = False
        stage_map = {2: self.stage2, 3: self.stage3, 4: self.stage4}
        for idx, stage in stage_map.items():
            if self.frozen_stages >= idx:
                stage.eval()
                for param in stage.parameters():
                    param.requires_grad = False

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        x = self.conv1(x)
        x = self.maxpool(x)

        outputs: List[torch.Tensor] = []
        for idx, stage in ((2, self.stage2), (3, self.stage3), (4, self.stage4)):
            x = stage(x)
            if idx in self.out_stages:
                outputs.append(x)
        return outputs
