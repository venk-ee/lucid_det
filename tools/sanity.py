"""
Unified Sanity Smoke Test:
Verifies all 3 supported detector architectures on CUDA:
  1. RTMDet (arch=tiny, arch=s)
  2. YOLOX (arch=s)
  3. YOLOv1 (Darknet-24 + FC Head)
Covers forward pass, target assignment, multi-task loss computation,
backward gradient flow, and inference multi-class NMS decoding.
"""

import os
import sys

# Ensure repo root is on sys.path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch

from losses import GIoULoss, NanoDetPlusLoss, QualityFocalLoss, YOLOv1Loss, det_loss
from models import YOLOX, NanoDetPlus, RTMDet, YOLOv1


def run_rtmdet_sanity(
    device: torch.device, arch: str = "tiny", num_classes: int = 80, batch_size: int = 1
) -> None:
    print(f"\n--- [RTMDet] arch={arch}, classes={num_classes} ---")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model = RTMDet(arch=arch, num_classes=num_classes).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Params: {total_params:,}")

    model.train()
    dummy_imgs = torch.randn(batch_size, 3, 640, 640, device=device)
    outputs = model(dummy_imgs, training_override=True)

    dummy_gt_boxes = [
        torch.tensor([[50.0, 50.0, 200.0, 200.0]], device=device) for _ in range(batch_size)
    ]
    dummy_gt_labels = [torch.tensor([0], device=device) for _ in range(batch_size)]

    # Direct dependency injection of loss modules
    total_loss, loss_dict = det_loss(
        model_out=outputs,
        gt_boxes_list=dummy_gt_boxes,
        gt_labels_list=dummy_gt_labels,
        cls_loss=QualityFocalLoss(),
        box_loss=GIoULoss(),
    )
    print(
        f"  Train Loss: Total={total_loss.item():.4f} | Cls={loss_dict['loss_cls'].item():.4f} | Box={loss_dict['loss_box'].item():.4f}"
    )

    assert torch.isfinite(total_loss), "Loss must be finite!"
    model.zero_grad()
    total_loss.backward()

    grads = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0, "No gradients computed!"
    print(f"  Backward pass OK ({len(grads)} tensors with gradients)")

    model.eval()
    with torch.no_grad():
        infer_out = model(dummy_imgs, training_override=False)
    detections = (
        infer_out.detections if hasattr(infer_out, "detections") else infer_out["detections"]
    )
    assert len(detections) == batch_size
    print(f"  Inference NMS decoding OK (Batch={len(detections)})")
    print(f"  [PASS] RTMDet ({arch}) PASSED")

    del model, dummy_imgs, outputs, total_loss
    if device.type == "cuda":
        torch.cuda.empty_cache()


def run_yolox_sanity(
    device: torch.device, arch: str = "s", num_classes: int = 80, batch_size: int = 1
) -> None:
    print(f"\n--- [YOLOX] arch={arch}, classes={num_classes} ---")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model = YOLOX(arch=arch, num_classes=num_classes).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Params: {total_params:,}")

    model.train()
    dummy_imgs = torch.randn(batch_size, 3, 640, 640, device=device)
    outputs = model(dummy_imgs, training_override=True)

    dummy_gt_boxes = [
        torch.tensor([[50.0, 50.0, 200.0, 200.0]], device=device) for _ in range(batch_size)
    ]
    dummy_gt_labels = [torch.tensor([0], device=device) for _ in range(batch_size)]

    # Direct dependency injection of loss modules
    total_loss, loss_dict = det_loss(
        model_out=outputs,
        gt_boxes_list=dummy_gt_boxes,
        gt_labels_list=dummy_gt_labels,
        cls_loss=QualityFocalLoss(),
        box_loss=GIoULoss(),
    )
    print(
        f"  Train Loss: Total={total_loss.item():.4f} | Cls={loss_dict['loss_cls'].item():.4f} | Box={loss_dict['loss_box'].item():.4f}"
    )

    assert torch.isfinite(total_loss), "Loss must be finite!"
    model.zero_grad()
    total_loss.backward()

    grads = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0, "No gradients computed!"
    print(f"  Backward pass OK ({len(grads)} tensors with gradients)")

    model.eval()
    with torch.no_grad():
        infer_out = model(dummy_imgs, training_override=False)
    detections = (
        infer_out.detections if hasattr(infer_out, "detections") else infer_out["detections"]
    )
    assert len(detections) == batch_size
    print(f"  Inference NMS decoding OK (Batch={len(detections)})")
    print(f"  [PASS] YOLOX ({arch}) PASSED")

    del model, dummy_imgs, outputs, total_loss
    if device.type == "cuda":
        torch.cuda.empty_cache()


def run_yolov1_sanity(
    device: torch.device,
    num_classes: int = 20,
    S: int = 7,
    B: int = 2,
    batch_size: int = 1,
) -> None:
    print(f"\n--- [YOLOv1] classes={num_classes}, S={S}, B={B} ---")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model = YOLOv1(num_classes=num_classes, split_size=S, num_boxes=B).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Params: {total_params:,}")

    model.train()
    dummy_imgs = torch.randn(batch_size, 3, 448, 448, device=device)
    outputs = model(dummy_imgs, training_override=True)

    # YOLOv1 Target format: (B, S, S, C + 5)
    dummy_targets = torch.zeros(batch_size, S, S, num_classes + 5, device=device)
    # Put one object at cell (3, 3)
    dummy_targets[:, 3, 3, 0] = 1.0
    dummy_targets[:, 3, 3, num_classes] = 1.0
    dummy_targets[:, 3, 3, num_classes + 1 : num_classes + 5] = torch.tensor(
        [0.5, 0.5, 1.4, 1.4], device=device
    )

    loss_fn = YOLOv1Loss(split_size=S, num_boxes=B, num_classes=num_classes)
    total_loss, loss_dict = loss_fn(outputs, dummy_targets)
    print(
        f"  Train Loss: Total={total_loss.item():.4f} | Coord={loss_dict['loss_coord'].item():.4f} | Obj={loss_dict['loss_obj'].item():.4f} | NoObj={loss_dict['loss_noobj'].item():.4f}"
    )

    assert torch.isfinite(total_loss), "Loss must be finite!"
    model.zero_grad()
    total_loss.backward()

    grads = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0, "No gradients computed!"
    print(f"  Backward pass OK ({len(grads)} tensors with gradients)")

    model.eval()
    with torch.no_grad():
        infer_out = model(dummy_imgs, training_override=False)
    detections = (
        infer_out.detections if hasattr(infer_out, "detections") else infer_out["detections"]
    )
    assert len(detections) == batch_size
    print(f"  Inference NMS decoding OK (Batch={len(detections)})")
    print("  [PASS] YOLOv1 PASSED")

    del model, dummy_imgs, outputs, total_loss
    if device.type == "cuda":
        torch.cuda.empty_cache()


def run_nanodet_plus_sanity(
    device: torch.device, arch: str = "m", num_classes: int = 80, batch_size: int = 1
) -> None:
    print(f"\n--- [NanoDetPlus] arch={arch}, classes={num_classes} ---")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model = NanoDetPlus(arch=arch, num_classes=num_classes).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Params: {total_params:,}")

    model.train()
    dummy_imgs = torch.randn(batch_size, 3, 416, 416, device=device)
    outputs = model(dummy_imgs, training_override=True)

    dummy_gt_boxes = [
        torch.tensor([[40.0, 40.0, 180.0, 180.0]], device=device) for _ in range(batch_size)
    ]
    dummy_gt_labels = [torch.tensor([0], device=device) for _ in range(batch_size)]

    loss_fn = NanoDetPlusLoss()
    total_loss, loss_dict = loss_fn(outputs, dummy_gt_boxes, dummy_gt_labels)
    print(
        f"  Train Loss: Total={total_loss.item():.4f} | Cls={loss_dict['loss_cls'].item():.4f} "
        f"| Box={loss_dict['loss_box'].item():.4f} | DFL={loss_dict['loss_dfl'].item():.4f}"
    )

    assert torch.isfinite(total_loss), "Loss must be finite!"
    model.zero_grad()
    total_loss.backward()

    grads = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0, "No gradients computed!"
    print(f"  Backward pass OK ({len(grads)} tensors with gradients)")

    model.eval()
    with torch.no_grad():
        infer_out = model(dummy_imgs, training_override=False)
    detections = (
        infer_out.detections if hasattr(infer_out, "detections") else infer_out["detections"]
    )
    assert len(detections) == batch_size
    print(f"  Inference NMS decoding OK (Batch={len(detections)})")
    print(f"  [PASS] NanoDetPlus ({arch}) PASSED")

    del model, dummy_imgs, outputs, total_loss
    if device.type == "cuda":
        torch.cuda.empty_cache()


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch Version: {torch.__version__} | Device: {device}")
    if device.type == "cuda":
        print(f"CUDA Device: {torch.cuda.get_device_name(0)}")

    print("\n==================================================")
    print("RUNNING 3-IN-1 UNIFIED DETECTOR SANITY SUITE")
    print("==================================================")

    # 1. RTMDet
    run_rtmdet_sanity(device, arch="tiny", num_classes=80)
    run_rtmdet_sanity(device, arch="s", num_classes=80)

    # 2. YOLOX
    run_yolox_sanity(device, arch="s", num_classes=80)

    # 3. YOLOv1
    run_yolov1_sanity(device, num_classes=20, S=7, B=2)

    # 4. NanoDetPlus
    run_nanodet_plus_sanity(device, arch="m", num_classes=80)

    print(
        f"\nALL 4 MODEL FAMILIES (RTMDet, YOLOX, YOLOv1, NanoDetPlus) PASSED ON {device.type.upper()}!"
    )


if __name__ == "__main__":
    main()
