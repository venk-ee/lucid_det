"""
NanoDet-Plus multi-task loss integrating Dynamic Soft Label Assigner,
Quality Focal Loss (QFL), Distribution Focal Loss (DFL), GIoU Loss,
and optional training-only AGM auxiliary supervision.
"""

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from assigners.simota import dynamic_soft_label_assign
from losses.dfl import DistributionFocalLoss
from losses.iou_loss import GIoULoss
from losses.qfl import QualityFocalLoss


def _bbox_to_ltrb(
    centers: torch.Tensor,
    strides: torch.Tensor,
    bbox_targets: torch.Tensor,
) -> torch.Tensor:
    """Convert xyxy pixel targets to stride-normalized (l, t, r, b) distances."""
    x1, y1, x2, y2 = bbox_targets.unbind(dim=-1)
    cx, cy = centers.unbind(dim=-1)
    s = strides.squeeze(-1)
    left = (cx - x1) / s
    top = (cy - y1) / s
    right = (x2 - cx) / s
    bottom = (y2 - cy) / s
    return torch.stack((left, top, right, bottom), dim=-1)


class NanoDetPlusLoss(nn.Module):
    """
    Unified loss for NanoDet-Plus (main head + optional AGM auxiliary head).

    Args:
        qfl_beta: Beta exponent for QualityFocalLoss (default: 2.0).
        cls_weight: Classification loss weight (default: 1.0).
        box_weight: GIoU box regression loss weight (default: 2.0).
        dfl_weight: Distribution Focal Loss weight (default: 0.25).
        aux_weight: Weight applied to AGM auxiliary head loss when present (default: 1.0).
        soft_center_radius: Center prior radius multiplier for DSLA (default: 1.8).
        topk: Top-k IoU priors for DSLA dynamic k estimation (default: 5).
    """

    def __init__(
        self,
        qfl_beta: float = 2.0,
        cls_weight: float = 1.0,
        box_weight: float = 2.0,
        dfl_weight: float = 0.25,
        aux_weight: float = 1.0,
        soft_center_radius: float = 1.8,
        topk: int = 5,
    ) -> None:
        super().__init__()
        self.cls_weight = cls_weight
        self.box_weight = box_weight
        self.dfl_weight = dfl_weight
        self.aux_weight = aux_weight
        self.soft_center_radius = soft_center_radius
        self.topk = topk

        self.qfl = QualityFocalLoss(beta=qfl_beta)
        self.giou = GIoULoss()
        self.dfl = DistributionFocalLoss(reduction="none")

    def _assign_batch(
        self,
        head_out: Any,
        gt_boxes_list: List[torch.Tensor],
        gt_labels_list: List[torch.Tensor],
    ) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        pred_cls = head_out["pred_cls"]
        pred_boxes = head_out["pred_boxes"]
        centers = head_out["anchor_centers"]
        strides = head_out["anchor_strides"]
        if strides.ndim == 1:
            strides = strides.unsqueeze(-1)

        batch_size, _, num_classes = pred_cls.shape
        device = pred_cls.device
        assignments: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for b in range(batch_size):
            gb = gt_boxes_list[b].to(device)
            gl = gt_labels_list[b].to(device)
            assignments.append(
                dynamic_soft_label_assign(
                    pred_cls_logits=pred_cls[b].detach().float(),
                    pred_boxes=pred_boxes[b].detach().float(),
                    centers=centers.float(),
                    strides=strides.float(),
                    gt_boxes=gb,
                    gt_labels=gl,
                    num_classes=num_classes,
                    soft_center_radius=self.soft_center_radius,
                    topk=self.topk,
                )
            )
        return assignments

    def _compute_single_head_loss(
        self,
        head_out: Any,
        gt_boxes_list: List[torch.Tensor],
        gt_labels_list: List[torch.Tensor],
        assignments: Optional[List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pred_cls = head_out["pred_cls"]
        pred_boxes = head_out["pred_boxes"]
        pred_dist = getattr(head_out, "pred_dist", None)
        if pred_dist is None and isinstance(head_out, dict):
            pred_dist = head_out.get("pred_dist")

        centers = head_out["anchor_centers"]
        strides = head_out["anchor_strides"]
        if strides.ndim == 1:
            strides = strides.unsqueeze(-1)

        batch_size, _, num_classes = pred_cls.shape
        if assignments is None:
            assignments = self._assign_batch(head_out, gt_boxes_list, gt_labels_list)

        cls_parts: List[torch.Tensor] = []
        box_parts: List[torch.Tensor] = []
        dfl_parts: List[torch.Tensor] = []
        avg_terms: List[torch.Tensor] = []

        for b in range(batch_size):
            labels, label_weights, bbox_targets, assign_metrics = assignments[b]

            pc_f = pred_cls[b].float()
            pb_f = pred_boxes[b].float()

            target_scores = torch.zeros_like(pc_f)
            pos = labels < num_classes
            if pos.any():
                target_scores[pos, labels[pos]] = assign_metrics[pos]

            cls_parts.append(self.qfl(pc_f, target_scores).sum(-1) * label_weights)
            avg_terms.append(assign_metrics.sum())

            if pos.any():
                iou = self.giou(pb_f[pos], bbox_targets[pos])
                box_parts.append(iou * assign_metrics[pos])

                if pred_dist is not None:
                    num_bins = pred_dist.shape[-1] // 4
                    pos_dist = pred_dist[b, pos].reshape(-1, 4, num_bins)
                    ltrb_targets = _bbox_to_ltrb(
                        centers[pos].float(), strides[pos].float(), bbox_targets[pos]
                    )
                    dfl_loss_per_edge = self.dfl(pos_dist, ltrb_targets)
                    dfl_weighted = dfl_loss_per_edge.mean(dim=-1) * assign_metrics[pos]
                    dfl_parts.append(dfl_weighted)

        avg_factor = torch.stack(avg_terms).sum().clamp(min=1.0)
        loss_cls = torch.cat(cls_parts).sum() / avg_factor
        loss_box = (
            torch.cat(box_parts).sum() / avg_factor if box_parts else pred_boxes.float().sum() * 0.0
        )
        loss_dfl = (
            torch.cat(dfl_parts).sum() / avg_factor if dfl_parts else pred_boxes.float().sum() * 0.0
        )
        return loss_cls, loss_box, loss_dfl, avg_factor

    def forward(
        self,
        model_out: Any,
        gt_boxes_list: List[torch.Tensor],
        gt_labels_list: List[torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        aux_out = getattr(model_out, "aux_outputs", None)
        if aux_out is None and isinstance(model_out, dict):
            aux_out = model_out.get("aux_outputs")

        same_grid = (
            aux_out is not None
            and aux_out["pred_cls"].shape == model_out["pred_cls"].shape
        )
        shared_assignments = (
            self._assign_batch(aux_out, gt_boxes_list, gt_labels_list)
            if same_grid
            else None
        )

        loss_cls, loss_box, loss_dfl, avg_factor = self._compute_single_head_loss(
            model_out,
            gt_boxes_list,
            gt_labels_list,
            assignments=shared_assignments,
        )
        total_loss = (
            self.cls_weight * loss_cls + self.box_weight * loss_box + self.dfl_weight * loss_dfl
        )

        loss_dict: Dict[str, torch.Tensor] = {
            "loss_cls": loss_cls,
            "loss_box": loss_box,
            "loss_dfl": loss_dfl,
            "avg_factor": avg_factor,
        }

        if aux_out is not None and self.aux_weight > 0.0:
            aux_cls, aux_box, aux_dfl, _ = self._compute_single_head_loss(
                aux_out,
                gt_boxes_list,
                gt_labels_list,
                assignments=shared_assignments,
            )
            loss_aux = (
                self.cls_weight * aux_cls + self.box_weight * aux_box + self.dfl_weight * aux_dfl
            )
            total_loss = total_loss + self.aux_weight * loss_aux
            loss_dict["loss_aux"] = loss_aux

        return total_loss, loss_dict
