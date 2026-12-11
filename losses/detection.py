import torch
import torch.nn.functional as F
from torch import nn

from .box import BOX_LOSS_NAMES, box_regression_loss


class DetectionLoss(nn.Module):
    """Point-assignment detector loss with configurable classification and box terms."""

    requires_fi = False

    def __init__(
        self,
        classification_loss="focal",
        box_loss="smooth_l1",
        box_loss_beta=1.0,
        focal_alpha=0.25,
        focal_gamma=2.0,
    ):
        super().__init__()
        if classification_loss not in {"bce", "focal"}:
            raise ValueError("classification_loss must be 'bce' or 'focal'.")
        if box_loss not in BOX_LOSS_NAMES:
            raise ValueError(f"box_loss must be one of {BOX_LOSS_NAMES}.")
        self.classification_loss = classification_loss
        self.box_loss = box_loss
        self.box_loss_beta = box_loss_beta
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma

    def forward(self, outputs, targets, strides):
        predictions = outputs["detection"]
        level_count = len(predictions)
        total_classification = predictions[0]["class_logits"].new_zeros(())
        total_regression = predictions[0]["box_distances"].new_zeros(())
        positive_count = predictions[0]["class_logits"].new_zeros(())
        level_ranges = [64 * (2**index) for index in range(level_count - 1)]

        prepared_targets = []
        for target in targets:
            boxes = target["boxes"]
            widths = (boxes[:, 2] - boxes[:, 0]).clamp_min(0)
            heights = (boxes[:, 3] - boxes[:, 1]).clamp_min(0)
            box_sizes = torch.maximum(widths, heights)
            assigned_levels = torch.zeros_like(box_sizes, dtype=torch.long)
            for boundary in level_ranges:
                assigned_levels += (box_sizes >= boundary).long()
            prepared_targets.append((boxes, target["labels"], assigned_levels))

        for level_index, (prediction, stride) in enumerate(zip(predictions, strides)):
            logits = prediction["class_logits"]
            distances = prediction["box_distances"]
            batch_size, _, height, width = logits.shape
            class_targets = torch.zeros_like(logits)
            box_targets = torch.zeros_like(distances)
            corner_targets = torch.zeros_like(distances) if self.box_loss != "smooth_l1" else None
            positive = torch.zeros(
                (batch_size, height, width), dtype=torch.bool, device=logits.device
            )

            for batch_index, (all_boxes, all_labels, assigned_levels) in enumerate(prepared_targets):
                selected = assigned_levels == level_index
                boxes = all_boxes[selected]
                labels = all_labels[selected]
                if boxes.shape[0] == 0:
                    continue

                centers = (boxes[:, :2] + boxes[:, 2:]) * 0.5
                columns = (centers[:, 0] / stride).long().clamp(0, width - 1)
                rows = (centers[:, 1] / stride).long().clamp(0, height - 1)

                # Keep the first box when multiple centers quantize to one feature cell.
                cell_ids = rows * width + columns
                order = torch.argsort(cell_ids, stable=True)
                sorted_cells = cell_ids[order]
                first = torch.ones_like(sorted_cells, dtype=torch.bool)
                first[1:] = sorted_cells[1:] != sorted_cells[:-1]
                keep = order[first]
                boxes, labels = boxes[keep], labels[keep]
                rows, columns = rows[keep], columns[keep]

                point_x = (columns.to(distances.dtype) + 0.5) * stride
                point_y = (rows.to(distances.dtype) + 0.5) * stride
                ltrb = torch.stack(
                    (
                        point_x - boxes[:, 0],
                        point_y - boxes[:, 1],
                        boxes[:, 2] - point_x,
                        boxes[:, 3] - point_y,
                    ),
                    dim=1,
                ).clamp_min(0) / stride
                box_targets[batch_index].permute(1, 2, 0)[rows, columns] = ltrb
                class_targets[batch_index].permute(1, 2, 0)[rows, columns, labels] = 1.0
                positive[batch_index, rows, columns] = True
                if corner_targets is not None:
                    corner_targets[batch_index].permute(1, 2, 0)[rows, columns] = boxes

            positive_count = positive_count + positive.sum()
            cross_entropy = F.binary_cross_entropy_with_logits(
                logits, class_targets, reduction="none"
            )
            if self.classification_loss == "focal":
                probability = logits.sigmoid()
                p_t = probability * class_targets + (1 - probability) * (1 - class_targets)
                alpha_t = (
                    self.focal_alpha * class_targets
                    + (1 - self.focal_alpha) * (1 - class_targets)
                )
                cross_entropy = alpha_t * (1 - p_t).pow(self.focal_gamma) * cross_entropy
            total_classification = total_classification + cross_entropy.sum()

            predicted_boxes = distances.permute(0, 2, 3, 1)[positive]
            expected_boxes = box_targets.permute(0, 2, 3, 1)[positive]
            if self.box_loss == "smooth_l1":
                total_regression = total_regression + box_regression_loss(
                    predicted_boxes,
                    expected_boxes,
                    self.box_loss,
                    beta=self.box_loss_beta,
                )
            else:
                positive_indices = positive.nonzero(as_tuple=True)
                _, rows, columns = positive_indices
                point_x = (columns.to(distances.dtype) + 0.5) * stride
                point_y = (rows.to(distances.dtype) + 0.5) * stride
                predicted_pixels = predicted_boxes * stride
                predicted_xyxy = torch.stack(
                    (
                        point_x - predicted_pixels[:, 0],
                        point_y - predicted_pixels[:, 1],
                        point_x + predicted_pixels[:, 2],
                        point_y + predicted_pixels[:, 3],
                    ),
                    dim=1,
                )
                target_xyxy = corner_targets.permute(0, 2, 3, 1)[positive]
                total_regression = total_regression + box_regression_loss(
                    predicted_xyxy,
                    target_xyxy,
                    self.box_loss,
                )

        normalizer = positive_count.clamp_min(1)
        classification = total_classification / normalizer
        box_regression = total_regression / normalizer
        detection = classification + box_regression
        zero = detection.new_zeros(())
        return {
            "total": detection,
            "detection": detection,
            "classification": classification,
            "box_regression": box_regression,
            "fatigue_index": zero,
            "positive_count": positive_count.detach(),
        }
