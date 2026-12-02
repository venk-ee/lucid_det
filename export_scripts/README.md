# Export Scripts

Export LucidDet detectors (`rtmdet`, `yolox`, `nanodet_plus`) to ONNX (opset 17) with raw decoded `boxes` and sigmoid `scores` (no NMS), and verify numerical parity with ONNXRuntime.

## Quick Start

```bash
# Export from .pth or .safetensors (auto-infers arch, num_classes, img_size from metadata)
./export.sh rtmdet --weights checkpoints/rtmdet_s.pth
./export.sh yolox --weights checkpoints/yolox_s.pth --dynamic

# Export NanoDet-Plus (random init or trained checkpoint)
./export.sh nanodet_plus --arch m --img-size 416
```

## Common Flags

- `--weights`: Path to `.pth` or `.safetensors` checkpoint
- `--out`: Output `.onnx` path (default: `outputs/<family>_<arch>.onnx`)
- `--arch`: Model scale override (e.g. `tiny`, `s`, `m`, `l`, `x`, `m-0.5x`, `m-1.5x`)
- `--img-size`: Square input resolution (default: `640`, or `416` for `nanodet_plus`)
- `--dynamic`: Enable dynamic `batch`, `height`, and `width` axes
- `--opset`: ONNX opset version (default: `17`)
- `--atol`: ONNXRuntime parity tolerance (default: `1e-2`)
- `--skip-verify`: Skip `onnx.checker` and ONNXRuntime parity check
