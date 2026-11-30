"""
RTMDet weight converter plugin and model presets.
Handles OpenMMLab / MMYOLO checkpoints with safe unpickling,
data_preprocessor removal, and bbox_head/depthwise/pointwise key remapping.
"""

import pickle
from typing import Any, Dict, Tuple

import torch

from weights.base import ModelWeightPreset
from weights.io import extract_state_dict

_RTM_PREFIX_MAP: Tuple[Tuple[str, str], ...] = (
    ("bbox_head.head_module.", "head."),
    ("bbox_head.", "head."),
    ("neck.reduce_layers.2.", "neck.reduce_layers.0."),
    ("neck.top_down_layers.0.0.", "neck.top_down_blocks.0."),
    ("neck.top_down_layers.0.1.", "neck.reduce_layers.1."),
    ("neck.top_down_layers.1.", "neck.top_down_blocks.1."),
    ("neck.downsample_layers.", "neck.downsamples."),
    ("neck.bottom_up_layers.", "neck.bottom_up_blocks."),
    ("neck.out_layers.", "neck.out_convs."),
)

_RTM_TOKEN_MAP: Dict[str, str] = {
    "depthwise_conv": "dw",
    "pointwise_conv": "pw",
}


def translate_rtmdet_key(key: str) -> str:
    """Remap OpenMMLab MMDetection / MMYOLO RTMDet key to LucidDet naming."""
    for src, dst in _RTM_PREFIX_MAP:
        if key.startswith(src):
            key = dst + key[len(src) :]
            break

    parts = key.split(".")
    return ".".join(_RTM_TOKEN_MAP.get(token, token) for token in parts)


def safe_unpickle_load(f: Any) -> Any:
    """Safe unpickler mock that ignores missing mmcv/mmengine modules in pickles."""

    class SafeUnpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str) -> Any:
            if any(module.startswith(pkg) for pkg in ("mmengine", "mmcv", "mmdet", "mmyolo")):
                return type(name, (), {})
            return super().find_class(module, name)

    return SafeUnpickler(f).load()


def convert_rtmdet(raw_sd: Any, preset: ModelWeightPreset) -> Dict[str, torch.Tensor]:
    """
    Convert OpenMMLab RTMDet checkpoint to clean LucidDet state_dict.

    Args:
        raw_sd: Raw checkpoint dictionary loaded from disk.
        preset: ModelWeightPreset specifying target architecture.

    Returns:
        clean_sd: Clean state dict matching build_rtmdet(arch=preset.arch, num_classes=preset.num_classes).
    """
    sd = extract_state_dict(raw_sd)
    clean_sd: Dict[str, torch.Tensor] = {}

    for k, v in sd.items():
        if not isinstance(v, torch.Tensor):
            continue

        # Strip module. wrapper
        if k.startswith("module."):
            k = k[7:]

        # Filter out OpenMMLab input preprocessor stats
        if k.startswith("data_preprocessor."):
            continue

        clean_sd[translate_rtmdet_key(k)] = v

    return clean_sd


PRESETS: Tuple[ModelWeightPreset, ...] = (
    ModelWeightPreset(
        name="rtmdet_s",
        family="rtmdet",
        arch="s",
        builder_fn="build_rtmdet",
        num_classes=80,
        url="https://download.openmmlab.com/mmyolo/v0/rtmdet/rtmdet_s_syncbn_fast_8xb32-300e_coco/rtmdet_s_syncbn_fast_8xb32-300e_coco_20221230_182329-0a8c901a.pth",
        cache_hints=(),
        color_space="RGB",
        mean=(123.675, 116.28, 103.53),
        std=(58.395, 57.12, 57.375),
        input_size=(640, 640),
        description="RTMDet-s pretrained on COCO (80 classes, 40.3 mAP)",
    ),
    ModelWeightPreset(
        name="rtmdet_tiny",
        family="rtmdet",
        arch="tiny",
        builder_fn="build_rtmdet",
        num_classes=80,
        url="https://download.openmmlab.com/mmyolo/v0/rtmdet/rtmdet_tiny_syncbn_fast_8xb32-300e_coco/rtmdet_tiny_syncbn_fast_8xb32-300e_coco_20230102_140117-dbb1dc83.pth",
        cache_hints=(),
        color_space="RGB",
        mean=(123.675, 116.28, 103.53),
        std=(58.395, 57.12, 57.375),
        input_size=(640, 640),
        description="RTMDet-tiny pretrained on COCO (80 classes, 33.2 mAP)",
    ),
    *(
        ModelWeightPreset(
            name=f"rtmdet_{_arch}",
            family="rtmdet",
            arch=_arch,
            builder_fn="build_rtmdet",
            num_classes=80,
            url=_url,
            cache_hints=(),
            color_space="RGB",
            mean=(123.675, 116.28, 103.53),
            std=(58.395, 57.12, 57.375),
            input_size=(640, 640),
            description=_desc,
        )
        for _arch, _url, _desc in (
            (
                "m",
                "https://download.openmmlab.com/mmyolo/v0/rtmdet/rtmdet_m_syncbn_fast_8xb32-300e_coco/rtmdet_m_syncbn_fast_8xb32-300e_coco_20230102_135952-40af4fe8.pth",
                "RTMDet-m pretrained on COCO (80 classes)",
            ),
            (
                "l",
                "https://download.openmmlab.com/mmyolo/v0/rtmdet/rtmdet_l_syncbn_fast_8xb32-300e_coco/rtmdet_l_syncbn_fast_8xb32-300e_coco_20230102_135928-ee3abdc4.pth",
                "RTMDet-l pretrained on COCO (80 classes)",
            ),
        )
    ),
)
