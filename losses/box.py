import math

import torch
import torch.nn.functional as F


BOX_LOSS_NAMES = ("smooth_l1", "iou", "giou", "diou", "ciou", "eiou")


def box_regression_loss(predicted, target, loss_type="smooth_l1", beta=1.0):
    """Regression loss for xyxy boxes; Smooth L1 also accepts LTRB distances."""
    loss_type = loss_type.lower()
    if loss_type == "smooth_l1":
        return F.smooth_l1_loss(predicted, target, reduction="sum", beta=beta)
    if loss_type not in BOX_LOSS_NAMES:
        raise ValueError(f"Unknown box loss {loss_type!r}; choose from {BOX_LOSS_NAMES}.")

    eps = torch.finfo(predicted.dtype).eps
    pred_width = (predicted[:, 2] - predicted[:, 0]).clamp_min(0)
    pred_height = (predicted[:, 3] - predicted[:, 1]).clamp_min(0)
    target_width = (target[:, 2] - target[:, 0]).clamp_min(0)
    target_height = (target[:, 3] - target[:, 1]).clamp_min(0)

    inter_x1 = torch.maximum(predicted[:, 0], target[:, 0])
    inter_y1 = torch.maximum(predicted[:, 1], target[:, 1])
    inter_x2 = torch.minimum(predicted[:, 2], target[:, 2])
    inter_y2 = torch.minimum(predicted[:, 3], target[:, 3])
    intersection = (inter_x2 - inter_x1).clamp_min(0) * (inter_y2 - inter_y1).clamp_min(0)
    pred_area = pred_width * pred_height
    target_area = target_width * target_height
    union = pred_area + target_area - intersection
    iou = intersection / (union + eps)

    enclosing_x1 = torch.minimum(predicted[:, 0], target[:, 0])
    enclosing_y1 = torch.minimum(predicted[:, 1], target[:, 1])
    enclosing_x2 = torch.maximum(predicted[:, 2], target[:, 2])
    enclosing_y2 = torch.maximum(predicted[:, 3], target[:, 3])
    enclosing_width = (enclosing_x2 - enclosing_x1).clamp_min(0)
    enclosing_height = (enclosing_y2 - enclosing_y1).clamp_min(0)
    enclosing_diagonal = enclosing_width.square() + enclosing_height.square() + eps

    if loss_type == "iou":
        per_box = 1.0 - iou
    elif loss_type == "giou":
        enclosing_area = enclosing_width * enclosing_height
        giou = iou - (enclosing_area - union).clamp_min(0) / (enclosing_area + eps)
        per_box = 1.0 - giou
    else:
        pred_center_x = (predicted[:, 0] + predicted[:, 2]) * 0.5
        pred_center_y = (predicted[:, 1] + predicted[:, 3]) * 0.5
        target_center_x = (target[:, 0] + target[:, 2]) * 0.5
        target_center_y = (target[:, 1] + target[:, 3]) * 0.5
        center_distance = (pred_center_x - target_center_x).square() + (
            pred_center_y - target_center_y
        ).square()
        per_box = 1.0 - iou + center_distance / enclosing_diagonal
        if loss_type in {"ciou", "eiou"}:
            pred_ratio = torch.atan(pred_width / (pred_height + eps))
            target_ratio = torch.atan(target_width / (target_height + eps))
            aspect_difference = (4.0 / math.pi**2) * (target_ratio - pred_ratio).square()
            if loss_type == "ciou":
                with torch.no_grad():
                    alpha = aspect_difference / (1.0 - iou + aspect_difference + eps)
                per_box = per_box + alpha * aspect_difference
            else:
                per_box = per_box + (
                    (pred_width - target_width).square() / (enclosing_width.square() + eps)
                    + (pred_height - target_height).square() / (enclosing_height.square() + eps)
                )
    return per_box.sum()
