"""
NanoDetPlus detector model class.
Assembles ShuffleNetV2 backbone, GhostPAN neck, NanoDetPlusHead, and optional
training-only AGM (aux_fpn + aux_head).
"""

from pathlib import Path
from typing import Any, Dict, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from backbones.shufflenetv2 import ShuffleNetV2
from heads.nanodet_plus_head import NanoDetPlusHead
from models.single_stage import SingleStageDetector
from necks.ghost_pan import GhostPAN


class NanoDetPlus(SingleStageDetector):
    """
    NanoDet-Plus: Ultra-lightweight anchor-free detector with DFL and Assign Guidance Module (AGM).

    Args:
        arch: Model preset ('m-0.5x', 'm', 'm-1.5x'). Default: 'm'.
        num_classes: Number of foreground classes.
        reg_max: Maximum discrete DFL bin index (default: 7).
        use_aux: Enable training-only AGM (aux_fpn + aux_head). Automatically bypassed
            during eval() and export_mode=True.
        score_thresh: Confidence threshold for NMS filtering.
        nms_thresh: IoU threshold for NMS.
        max_num: Maximum detections per image.
        frozen_stages: Number of backbone stages to freeze (-1 freezes none).
        backbone: Optional custom backbone module.
        neck: Optional custom neck module.
        head: Optional custom head module.
        checkpoint: Optional checkpoint path to load.
        weights_only: Passed to torch.load when loading checkpoints.
    """

    ARCH_SETTINGS: Dict[str, Dict[str, Any]] = {
        "m-0.5x": {
            "backbone_arch": "0.5x",
            "neck_channels": 64,
            "feat_channels": 64,
            "aux_channels": 128,
        },
        "m": {
            "backbone_arch": "1.0x",
            "neck_channels": 96,
            "feat_channels": 96,
            "aux_channels": 192,
        },
        "m-1.5x": {
            "backbone_arch": "1.5x",
            "neck_channels": 128,
            "feat_channels": 128,
            "aux_channels": 256,
        },
    }

    def __init__(
        self,
        arch: str = "m",
        num_classes: int = 80,
        reg_max: int = 7,
        use_aux: bool = True,
        score_thresh: float = 0.05,
        nms_thresh: float = 0.6,
        max_num: int = 100,
        frozen_stages: int = -1,
        backbone: Optional[nn.Module] = None,
        neck: Optional[nn.Module] = None,
        head: Optional[nn.Module] = None,
        checkpoint: Optional[Union[str, Path]] = None,
        weights_only: bool = True,
        **kwargs: Any,
    ) -> None:
        if arch not in self.ARCH_SETTINGS:
            raise ValueError(
                f"Unknown NanoDetPlus arch '{arch}'. Available: {sorted(self.ARCH_SETTINGS.keys())}"
            )
        cfg = self.ARCH_SETTINGS[arch]

        if backbone is None:
            backbone = ShuffleNetV2(arch=cfg["backbone_arch"], frozen_stages=frozen_stages)

        in_channels = list(getattr(backbone, "out_channels", [116, 232, 464]))
        backbone_strides = tuple(getattr(backbone, "strides", (8, 16, 32)))
        neck_channels = cfg["neck_channels"]

        if neck is None:
            neck = GhostPAN(
                in_channels=in_channels,
                out_channels=neck_channels,
                num_csp_blocks=1,
                kernel_size=5,
                num_extra_level=1,
                in_strides=backbone_strides,
            )

        strides = tuple(getattr(neck, "strides", backbone_strides))
        head_in_channels = getattr(neck, "out_channels", neck_channels)
        if isinstance(head_in_channels, (list, tuple)):
            head_in_channels = head_in_channels[0]

        if head is None:
            head = NanoDetPlusHead(
                num_classes=num_classes,
                in_channels=head_in_channels,
                feat_channels=cfg["feat_channels"],
                stacked_convs=2,
                strides=strides,
                reg_max=reg_max,
                kernel_size=5,
            )

        super().__init__(
            backbone=backbone,
            neck=neck,
            head=head,
            score_thresh=score_thresh,
            nms_thresh=nms_thresh,
            max_num=max_num,
            checkpoint=None,
            weights_only=weights_only,
            strides=strides,
            **kwargs,
        )

        self.arch = arch
        self.num_classes = num_classes
        self.reg_max = reg_max
        self.use_aux = use_aux

        if use_aux:
            aux_channels = cfg["aux_channels"]
            num_extra = max(0, len(strides) - len(backbone_strides))
            self.aux_fpn: Optional[nn.Module] = GhostPAN(
                in_channels=in_channels,
                out_channels=aux_channels,
                num_csp_blocks=1,
                kernel_size=5,
                num_extra_level=num_extra,
                in_strides=backbone_strides,
            )
            aux_strides = tuple(getattr(self.aux_fpn, "strides", strides))
            main_out_channels = (
                getattr(neck, "out_channels", neck_channels) if neck is not None else in_channels
            )
            if isinstance(main_out_channels, (list, tuple)):
                aux_head_in_channels: Any = [int(c) + aux_channels for c in main_out_channels]
            else:
                aux_head_in_channels = int(main_out_channels) + aux_channels

            self.aux_head: Optional[nn.Module] = NanoDetPlusHead(
                num_classes=num_classes,
                in_channels=aux_head_in_channels,
                feat_channels=aux_channels,
                stacked_convs=2,
                strides=aux_strides,
                reg_max=reg_max,
                kernel_size=5,
            )
        else:
            self.aux_fpn = None
            self.aux_head = None

        if checkpoint is not None:
            self.load_checkpoint(checkpoint, weights_only=weights_only)

    def forward(
        self,
        x: torch.Tensor,
        training_override: Optional[bool] = None,
    ) -> Any:
        raw_feats = self.backbone(x)
        neck_feats = self.neck(raw_feats) if self.neck is not None else raw_feats
        outputs = self.head(neck_feats)

        is_training = self.training if training_override is None else training_override

        if (
            is_training
            and not self.export_mode
            and self.use_aux
            and self.aux_fpn is not None
            and self.aux_head is not None
        ):
            aux_feats = self.aux_fpn(raw_feats)
            if len(neck_feats) != len(aux_feats):
                raise ValueError(
                    f"AGM requires matching pyramid levels, got main={len(neck_feats)} and aux={len(aux_feats)}."
                )
            dual_feats = [
                torch.cat(
                    (
                        F.interpolate(
                            f.detach(),
                            size=aux_f.shape[-2:],
                            mode="bilinear",
                            align_corners=False,
                        )
                        if f.shape[-2:] != aux_f.shape[-2:]
                        else f.detach(),
                        aux_f,
                    ),
                    dim=1,
                )
                for f, aux_f in zip(neck_feats, aux_feats)
            ]
            outputs.aux_outputs = self.aux_head(dual_feats)

        if self.export_mode:
            return outputs

        if not is_training:
            return self.postprocess(outputs, x)

        return outputs
