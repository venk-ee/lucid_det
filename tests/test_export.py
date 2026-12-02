"""
Unit and numerical parity tests for ONNX export scripts (export_scripts/).
"""

from pathlib import Path

import numpy as np
import pytest
import torch

from export_scripts.common import export_to_onnx, verify_onnx
from export_scripts.nanodet_plus.export import main as export_nanodet_plus
from export_scripts.rtmdet.export import main as export_rtmdet
from export_scripts.yolox.export import main as export_yolox
from models import build_detector
from weights.io import save_checkpoint_file

ort = pytest.importorskip("onnxruntime")
pytest.importorskip("onnx")


@pytest.mark.parametrize(
    ("family", "arch", "img_size"),
    [
        ("rtmdet", "tiny", 320),
        ("yolox", "tiny", 320),
        ("nanodet_plus", "m", 320),
    ],
)
def test_onnx_export_and_ort_parity(tmp_path: Path, family: str, arch: str, img_size: int) -> None:
    """Exported ONNX graphs should pass onnx.checker and match PyTorch forward_export."""
    model = build_detector(family, arch=arch, num_classes=4).eval()
    out_path = tmp_path / f"{family}_{arch}.onnx"

    exported = export_to_onnx(
        model=model,
        onnx_path=out_path,
        img_size=img_size,
        batch_size=1,
        opset=17,
        dynamic=False,
        device="cpu",
    )
    assert exported.is_file()

    shapes, diffs = verify_onnx(
        onnx_path=exported,
        model=model,
        img_size=img_size,
        batch_size=1,
        atol=1e-2,
        rtol=1e-3,
        device="cpu",
    )
    assert shapes["boxes"][0] == 1 and shapes["boxes"][2] == 4
    assert shapes["scores"][0] == 1 and shapes["scores"][2] == 4
    assert shapes["boxes"][1] == shapes["scores"][1]
    assert diffs["boxes"] < 1e-4
    assert diffs["scores"] < 1e-4
    assert model.export_mode is False


def test_onnx_export_dynamic_axes(tmp_path: Path) -> None:
    """Dynamic-axis export should accept a different batch size and spatial resolution at runtime."""
    model = build_detector("rtmdet", arch="tiny", num_classes=4).eval()
    out_path = tmp_path / "rtmdet_dynamic.onnx"

    export_to_onnx(
        model=model,
        onnx_path=out_path,
        img_size=320,
        batch_size=1,
        opset=17,
        dynamic=True,
        device="cpu",
    )

    session = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    x = torch.randn(2, 3, 256, 256)
    with torch.no_grad():
        pt_boxes, pt_scores = model.forward_export(x)

    ort_boxes, ort_scores = session.run(["boxes", "scores"], {"images": x.numpy()})
    assert ort_boxes.shape == tuple(pt_boxes.shape)
    assert ort_scores.shape == tuple(pt_scores.shape)
    assert np.allclose(pt_boxes.numpy(), ort_boxes, rtol=1e-3, atol=1e-2)
    assert np.allclose(pt_scores.numpy(), ort_scores, rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize(
    ("runner", "family", "arch", "img_size"),
    [
        (export_rtmdet, "rtmdet", "tiny", 320),
        (export_yolox, "yolox", "tiny", 320),
        (export_nanodet_plus, "nanodet_plus", "m-0.5x", 320),
    ],
)
def test_family_export_launchers(
    tmp_path: Path, runner, family: str, arch: str, img_size: int
) -> None:
    """Per-family export_scripts/<family>/export.py launchers should export and verify."""
    out_path = tmp_path / f"{family}_{arch}.onnx"
    res = runner(
        [
            "--arch",
            arch,
            "--num-classes",
            "4",
            "--img-size",
            str(img_size),
            "--out",
            str(out_path),
        ]
    )
    assert res.family == family
    assert res.arch == arch
    assert res.onnx_path.is_file()
    assert res.verified is True


def test_family_export_supports_safetensors_and_meta(tmp_path: Path) -> None:
    """Launcher should load .safetensors weights and infer arch/num_classes/img_size from meta."""
    pytest.importorskip("safetensors")
    model = build_detector("rtmdet", arch="tiny", num_classes=5).eval()
    st_path = tmp_path / "rtmdet_tiny.safetensors"
    save_checkpoint_file(
        model.state_dict(),
        st_path,
        meta={"family": "rtmdet", "arch": "tiny", "num_classes": 5, "input_size": [320, 320]},
    )

    out_path = tmp_path / "from_safetensors.onnx"
    res = export_rtmdet(["--weights", str(st_path), "--out", str(out_path)])
    assert res.family == "rtmdet"
    assert res.arch == "tiny"
    assert res.input_shape == (1, 3, 320, 320)
    assert res.output_shapes["scores"] == (1, 2100, 5)
    assert res.verified is True
