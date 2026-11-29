"""
RTMDet detector model class.
Assembles CSPNeXt backbone, CSPNeXtPAFPN neck, and SepBNHead head.
"""

from pathlib import Path
from typing import Any, Optional, Union

import torch.nn as nn

from backbones import CSPNeXt
from heads import SepBNHead
from models.single_stage import SingleStageDetector
from necks import CSPNeXtPAFPN


class RTMDet(SingleStageDetector):
    """
    RTMDet: Real-Time Models for High-Precision Object Detection.
    Composes CSPNeXt Backbone -> CSPNeXtPAFPN Neck -> SepBNHead Head.
    Supports direct dependency injection of backbone, neck, and head modules.
    """

    def __init__(
        self,
        arch: str = "tiny",
        num_classes: int = 80,
        score_thresh: float = 0.05,
        nms_thresh: float = 0.65,
        max_num: int = 100,
        frozen_stages: int = -1,
        backbone: Optional[nn.Module] = None,
        neck: Optional[nn.Module] = None,
        head: Optional[nn.Module] = None,
        use_depthwise: Optional[bool] = None,
        num_csp_blocks: Optional[int] = None,
        checkpoint: Optional[Union[str, Path]] = None,
        weights_only: bool = True,
        **kwargs: Any,
    ) -> None:
        if backbone is None:
            backbone = CSPNeXt(arch=arch, frozen_stages=frozen_stages)

        deepen, _, preset_dw = CSPNeXt.PRESETS.get(arch, (0.333, 0.5, False))
        if use_depthwise is None:
            use_depthwise = preset_dw
        if num_csp_blocks is None:
            num_csp_blocks = max(round(3 * deepen), 1)

        in_channels = list(getattr(backbone, "out_channels", [96, 192, 384]))
        strides = tuple(getattr(backbone, "strides", (8, 16, 32)))
        neck_channels = in_channels[0]
        exp_on_reg = arch not in ("tiny", "tiny-dw")

        if neck is None:
            neck = CSPNeXtPAFPN(
                in_channels=in_channels,
                out_channels=neck_channels,
                num_csp_blocks=num_csp_blocks,
                use_depthwise=use_depthwise,
            )

        head_channels = getattr(neck, "out_channels", neck_channels)
        if isinstance(head_channels, (list, tuple)):
            head_channels = head_channels[0]

        if head is None:
            head = SepBNHead(
                num_classes=num_classes,
                in_channels=head_channels,
                feat_channels=head_channels,
                strides=strides,
                exp_on_reg=exp_on_reg,
                share_conv=True,
            )

        super().__init__(
            backbone=backbone,
            neck=neck,
            head=head,
            score_thresh=score_thresh,
            nms_thresh=nms_thresh,
            max_num=max_num,
            checkpoint=checkpoint,
            weights_only=weights_only,
            **kwargs,
        )
        self.arch = arch
        self.num_classes = num_classes
