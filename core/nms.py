"""
Non-Maximum Suppression (NMS) utilities.
"""

from typing import Dict, List, Optional, Tuple

import torch
from torchvision.ops import batched_nms


def _empty_candidates(
    boxes: torch.Tensor, scores: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    score_ref = scores if scores is not None else boxes
    empty_boxes = torch.empty((0, 4), device=boxes.device, dtype=boxes.dtype)
    empty_scores = torch.empty((0,), device=score_ref.device, dtype=score_ref.dtype)
    empty_labels = torch.empty((0,), device=boxes.device, dtype=torch.long)
    return empty_boxes, empty_scores, empty_labels


def _box_groups(anchor_strides: Optional[torch.Tensor], num_boxes: int) -> List[torch.Tensor]:
    """Box-index groups for per-level `nms_pre` (one group if strides unknown)."""
    if anchor_strides is None:
        return [torch.arange(num_boxes)]
    flat_strides = anchor_strides.reshape(-1)
    return [
        (flat_strides == stride).nonzero(as_tuple=True)[0] for stride in torch.unique(flat_strides)
    ]


def multiclass_nms(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    score_thresh: float = 0.05,
    nms_thresh: float = 0.65,
    max_num: int = 100,
    from_logits: bool = False,
    nms_pre: int = -1,
    multi_label: bool = False,
    anchor_strides: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Perform multi-class Non-Maximum Suppression on a single image's predictions.

    Args:
        boxes: Tensor of shape (N, 4) in (x1, y1, x2, y2) format.
        scores: Tensor of shape (N, num_classes) with class probabilities or logits.
        score_thresh: Minimum score threshold to retain a detection.
        nms_thresh: IoU threshold for inference Non-Maximum Suppression.
        max_num: Maximum number of detections to keep per image; <= 0 disables the cap.
        from_logits: If True, apply sigmoid to scores; if False (default),
            assume scores are probabilities in [0, 1].
        nms_pre: Top-k candidates kept before NMS, applied per feature level in
            multi-label mode when `anchor_strides` is given, globally otherwise;
            <= 0 disables the cap
            (MMDetection `test_cfg.nms_pre`; note MMDet applies it per FPN level).
        multi_label: If True, flatten all class scores per anchor so one anchor
            may emit multiple classes (MMDetection parity). If False, only the
            best class per anchor is kept.
        anchor_strides: Optional per-box feature strides of shape (N,) or (N, 1),
            used to group candidates by level for `nms_pre`.

    Returns:
        det_boxes: Tensor of shape (K, 4)
        det_scores: Tensor of shape (K,)
        det_labels: Tensor of shape (K,) with class indices (int64)

    Raises:
        ValueError: If `boxes`/`scores`/`anchor_strides` shapes are inconsistent.
    """
    if boxes.dim() != 2 or boxes.shape[1] != 4:
        raise ValueError(f"boxes must have shape (N, 4), got {tuple(boxes.shape)}")
    if scores.dim() != 2 or scores.shape[0] != boxes.shape[0]:
        raise ValueError(
            f"scores must have shape (N, C) matching boxes, got {tuple(scores.shape)} "
            f"for boxes {tuple(boxes.shape)}"
        )
    if anchor_strides is not None and anchor_strides.numel() != boxes.shape[0]:
        raise ValueError(
            f"anchor_strides must have one entry per box, got numel "
            f"{anchor_strides.numel()} for {boxes.shape[0]} boxes"
        )
    if scores.numel() == 0 or boxes.numel() == 0:
        return _empty_candidates(boxes, scores)

    if multi_label:
        # MMDet-style flatten + per-level top-k. Ranking raw logits is identical
        # (sigmoid is monotonic) and avoids full-matrix probabilities.
        num_classes = scores.shape[1]
        flat_raw = scores.reshape(-1)
        if nms_pre > 0:
            class_offset = torch.arange(num_classes, device=scores.device)
            cand_parts: List[torch.Tensor] = []
            score_parts: List[torch.Tensor] = []
            for group_box_idx in _box_groups(anchor_strides, boxes.shape[0]):
                group_box_idx = group_box_idx.to(scores.device)
                group_flat_idx = (group_box_idx.unsqueeze(1) * num_classes + class_offset).reshape(
                    -1
                )
                group_scores = flat_raw[group_flat_idx]
                if group_scores.numel() > nms_pre:
                    group_scores, top_pos = torch.topk(group_scores, nms_pre)
                    group_flat_idx = group_flat_idx[top_pos]
                cand_scores = group_scores.sigmoid() if from_logits else group_scores
                keep = cand_scores > score_thresh
                if keep.any():
                    cand_parts.append(group_flat_idx[keep])
                    score_parts.append(cand_scores[keep])
            if not cand_parts:
                return _empty_candidates(boxes, scores)
            cand_flat_idx = torch.cat(cand_parts)
            cand_scores = torch.cat(score_parts)
        else:
            all_scores = flat_raw.sigmoid() if from_logits else flat_raw
            cand_flat_idx = (all_scores > score_thresh).nonzero(as_tuple=True)[0]
            if cand_flat_idx.numel() == 0:
                return _empty_candidates(boxes, scores)
            cand_scores = all_scores[cand_flat_idx]
        cand_box_idx = cand_flat_idx // num_classes
        cand_labels = cand_flat_idx % num_classes
        cand_boxes = boxes[cand_box_idx]
    else:
        if from_logits:
            scores = scores.sigmoid()
        max_scores, max_labels = torch.max(scores, dim=-1)
        keep_mask = max_scores > score_thresh

        if not keep_mask.any():
            return _empty_candidates(boxes, scores)

        cand_boxes = boxes[keep_mask]
        cand_scores = max_scores[keep_mask]
        cand_labels = max_labels[keep_mask]
        if nms_pre > 0 and cand_scores.numel() > nms_pre:
            cand_scores, top_idx = torch.topk(cand_scores, nms_pre)
            cand_boxes = cand_boxes[top_idx]
            cand_labels = cand_labels[top_idx]

    # MMDetection drops degenerate boxes (min_bbox_size=0: w > 0 and h > 0).
    valid = (cand_boxes[:, 2] > cand_boxes[:, 0]) & (cand_boxes[:, 3] > cand_boxes[:, 1])
    if not valid.all():
        if not valid.any():
            return _empty_candidates(boxes, scores)
        cand_boxes, cand_scores, cand_labels = (
            cand_boxes[valid],
            cand_scores[valid],
            cand_labels[valid],
        )

    # batched_nms' class-offset trick needs non-negative coords; a common shift
    # preserves within-class IoU (original boxes are returned below).
    nms_boxes = cand_boxes
    min_coord = cand_boxes.min()
    if min_coord < 0:
        nms_boxes = cand_boxes - min_coord
    keep_idx = batched_nms(nms_boxes, cand_scores, cand_labels, nms_thresh)

    if max_num > 0 and keep_idx.numel() > max_num:
        keep_idx = keep_idx[:max_num]

    return cand_boxes[keep_idx], cand_scores[keep_idx], cand_labels[keep_idx]


def multiclass_nms_batch(
    pred_boxes: torch.Tensor,
    pred_cls: torch.Tensor,
    score_thresh: float = 0.05,
    nms_thresh: float = 0.65,
    max_num: int = 100,
    from_logits: bool = False,
    nms_pre: int = -1,
    multi_label: bool = False,
    anchor_strides: Optional[torch.Tensor] = None,
) -> List[Dict[str, torch.Tensor]]:
    """Batched multiclass NMS; see `multiclass_nms` for argument semantics.

    `pred_boxes` is (B, N, 4), `pred_cls` is (B, N, num_classes), and
    `anchor_strides` is shape (N,) shared across the batch or (B, N) per image.
    Returns a list of per-image dicts with keys 'boxes', 'scores', 'labels'.
    """
    batch_size = pred_boxes.shape[0]
    results = []

    for b in range(batch_size):
        batch_strides = None
        if anchor_strides is not None:
            per_image = (
                anchor_strides.dim() == 2
                and anchor_strides.shape[0] == batch_size
                and anchor_strides.shape[1] == pred_boxes.shape[1]
            )
            batch_strides = anchor_strides[b] if per_image else anchor_strides
        b_boxes, b_scores, b_labels = multiclass_nms(
            pred_boxes[b],
            pred_cls[b],
            score_thresh=score_thresh,
            nms_thresh=nms_thresh,
            max_num=max_num,
            from_logits=from_logits,
            nms_pre=nms_pre,
            multi_label=multi_label,
            anchor_strides=batch_strides,
        )
        results.append(
            {
                "boxes": b_boxes,
                "scores": b_scores,
                "labels": b_labels,
            }
        )

    return results
