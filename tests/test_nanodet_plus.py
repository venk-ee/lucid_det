"""Unit tests for NanoDet-Plus components, loss, and model contracts."""

from pathlib import Path

import pytest
import torch

from backbones import ShuffleNetV2, build_backbone
from core.outputs import DetectionOutput
from heads import NanoDetPlusHead, build_head
from losses import DistributionFocalLoss, NanoDetPlusLoss
from models import NanoDetPlus, build_detector
from necks import GhostPAN, build_neck
from weights.nanodet_plus import convert_nanodet_plus


@pytest.mark.parametrize(
    ("arch", "expected_channels"),
    [
        ("0.5x", (48, 96, 192)),
        ("1.0x", (116, 232, 464)),
        ("1.5x", (176, 352, 704)),
        ("2.0x", (244, 488, 976)),
    ],
)
def test_shufflenetv2_shapes(arch: str, expected_channels: tuple[int, ...]) -> None:
    backbone = ShuffleNetV2(arch=arch)
    assert backbone.out_channels == expected_channels
    assert backbone.strides == (8, 16, 32)

    x = torch.randn(2, 3, 320, 320)
    feats = backbone(x)
    assert len(feats) == 3
    for feat, ch, stride in zip(feats, expected_channels, (8, 16, 32)):
        assert feat.shape == (2, ch, 320 // stride, 320 // stride)


def test_ghost_pan_four_scales() -> None:
    neck = GhostPAN(in_channels=[116, 232, 464], out_channels=96, num_extra_level=1)
    assert neck.strides == (8, 16, 32, 64)
    feats = [
        torch.randn(2, 116, 40, 40),
        torch.randn(2, 232, 20, 20),
        torch.randn(2, 464, 10, 10),
    ]
    outs = neck(feats)
    assert len(outs) == 4
    for out, stride in zip(outs, (8, 16, 32, 64)):
        assert out.shape == (2, 96, 320 // stride, 320 // stride)


def test_registry_builders() -> None:
    assert isinstance(build_backbone("shufflenetv2", arch="1.0x"), ShuffleNetV2)
    assert isinstance(build_neck("ghost_pan", in_channels=[116, 232, 464]), GhostPAN)
    assert isinstance(build_head("nanodet_plus", num_classes=20, in_channels=96), NanoDetPlusHead)
    assert isinstance(build_detector("nanodet_plus", arch="m", num_classes=20), NanoDetPlus)


def test_dfl_loss_fp16_and_boundary() -> None:
    dfl = DistributionFocalLoss(reduction="mean")
    logits = torch.randn(10, 8, dtype=torch.float16, requires_grad=True)
    targets = torch.tensor(
        [0.0, 7.0, 3.25, 6.99, 1.5, 2.0, 4.1, 5.8, 0.1, 6.5], dtype=torch.float16
    )
    loss = dfl(logits, targets)
    assert loss.dtype == torch.float32
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


@pytest.mark.parametrize("arch", ["m-0.5x", "m", "m-1.5x"])
def test_nanodet_plus_train_backward_and_eval(arch: str) -> None:
    model = NanoDetPlus(arch=arch, num_classes=20, use_aux=True)
    loss_fn = NanoDetPlusLoss()

    x = torch.randn(2, 3, 320, 320)
    model.train()
    out = model(x, training_override=True)
    assert isinstance(out, DetectionOutput)
    assert out.pred_cls.shape[:2] == out.pred_boxes.shape[:2]
    assert out.pred_boxes.shape[-1] == 4
    assert out.pred_dist is not None
    assert out.aux_outputs is not None

    gt_boxes = [
        torch.tensor([[30.0, 40.0, 150.0, 180.0]], dtype=torch.float32),
        torch.zeros((0, 4), dtype=torch.float32),
    ]
    gt_labels = [
        torch.tensor([3], dtype=torch.long),
        torch.zeros((0,), dtype=torch.long),
    ]

    total_loss, loss_dict = loss_fn(out, gt_boxes, gt_labels)
    assert torch.isfinite(total_loss)
    assert "loss_aux" in loss_dict
    assert "loss_dfl" in loss_dict

    model.zero_grad()
    total_loss.backward()
    grad_count = sum(1 for p in model.parameters() if p.grad is not None)
    assert grad_count > 0

    model.eval()
    with torch.no_grad():
        eval_out = model(x, training_override=False)
    assert eval_out.aux_outputs is None
    assert eval_out.detections is not None
    assert len(eval_out.detections) == 2

    model.export_mode = True
    with torch.no_grad():
        export_out = model(x, training_override=True)
    assert export_out.aux_outputs is None
    assert export_out.detections is None


@pytest.mark.parametrize("preset", ["nanodet_plus_m_416", "nanodet_plus_m_1.5x_416"])
def test_convert_nanodet_plus_dummy_checkpoint(tmp_path: Path, preset: str) -> None:
    src = tmp_path / "src.pth"
    dst = tmp_path / "dst.pth"
    torch.save({}, src)

    result = convert_nanodet_plus(src, dst, preset=preset)

    assert result == dst
    assert dst.exists()
