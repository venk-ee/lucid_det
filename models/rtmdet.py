"""
RTMDet detector model class.
Assembles CSPNeXt backbone, CSPNeXtPAFPN neck, and SepBNHead head.
"""

import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Optional, Union

import torch.nn as nn

from backbones import CSPNeXt
from core.constants import RTMDET_BN_EPS
from heads import SepBNHead
from models.single_stage import SingleStageDetector
from necks import CSPNeXtPAFPN


class RTMDet(SingleStageDetector):
    """
    RTMDet: Real-Time Models for High-Precision Object Detection.
    Composes CSPNeXt Backbone -> CSPNeXtPAFPN Neck -> SepBNHead Head.
    Supports direct dependency injection of backbone, neck, and head modules.
    """

    _NUM_CSP_BLOCKS = {"tiny": 1, "tiny-dw": 1, "s": 1, "m": 2, "l": 3}

    def __init__(
        self,
        arch: str = "tiny",
        num_classes: int = 80,
        # Defaults follow MMDetection RTMDet test_cfg; override for fast inference.
        score_thresh: float = 0.001,
        nms_thresh: float = 0.65,
        max_num: int = 300,
        frozen_stages: int = -1,
        backbone: Optional[nn.Module] = None,
        neck: Optional[nn.Module] = None,
        head: Optional[nn.Module] = None,
        checkpoint: Optional[Union[str, Path]] = None,
        weights_only: bool = True,
        nms_pre: int = 30000,
        multi_label: bool = True,
        bn_eps: float = RTMDET_BN_EPS,
        **kwargs: Any,
    ) -> None:
        if backbone is None:
            backbone = CSPNeXt(arch=arch, frozen_stages=frozen_stages, bn_eps=bn_eps)

        in_channels = list(getattr(backbone, "out_channels", [96, 192, 384]))
        strides = tuple(getattr(backbone, "strides", (8, 16, 32)))
        neck_channels = in_channels[0]
        use_depthwise = arch == "tiny-dw"

        if neck is None:
            if arch not in self._NUM_CSP_BLOCKS:
                raise ValueError(
                    f"Unknown RTMDet arch {arch!r}; choose from {sorted(self._NUM_CSP_BLOCKS)} "
                    f"or pass a custom neck via dependency injection"
                )
            neck = CSPNeXtPAFPN(
                in_channels=in_channels,
                out_channels=neck_channels,
                num_csp_blocks=self._NUM_CSP_BLOCKS[arch],
                use_depthwise=use_depthwise,
                bn_eps=bn_eps,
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
                exp_on_reg=False,
                share_conv=True,
                bn_eps=bn_eps,
            )

        super().__init__(
            backbone=backbone,
            neck=neck,
            head=head,
            score_thresh=score_thresh,
            nms_thresh=nms_thresh,
            max_num=max_num,
            nms_pre=nms_pre,
            multi_label=multi_label,
            checkpoint=checkpoint,
            weights_only=weights_only,
            **kwargs,
        )
        self.arch = arch
        self.num_classes = num_classes

    def load_state_dict(
        self,
        state_dict: Mapping[str, Any],
        strict: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Warn when `strict=False` leaves `m`/`l` multi-block neck weights uninitialized."""
        result = super().load_state_dict(state_dict, strict=strict, **kwargs)
        if not strict and self.arch in ("m", "l"):
            missing_neck_blocks = [
                k for k in result.missing_keys if k.startswith("neck.") and ".blocks." in k
            ]
            if missing_neck_blocks:
                warnings.warn(
                    f"RTMDet(arch={self.arch!r}) uses {self._NUM_CSP_BLOCKS[self.arch]} neck CSP blocks; "
                    f"{len(missing_neck_blocks)} neck block key(s) were missing from the checkpoint and remain "
                    f"randomly initialized (e.g. {missing_neck_blocks[0]}).",
                    UserWarning,
                    stacklevel=2,
                )
        return result
