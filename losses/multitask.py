import torch
import torch.nn.functional as F
from torch import nn

from .detection import DetectionLoss


class MultiTaskLoss(nn.Module):
    """Multi-task detection, masked FI regression, and optional region-attention objective.

    Supports both fixed scalar weights (with stage-level overrides) and Kendall-style
    homoscedastic uncertainty weighting via clamped ``log_vars``.
    """

    requires_fi = True

    def __init__(
        self,
        fi_weight=0.3,
        region_attention_weight=0.0,
        eye_landmark_indices=(),
        mouth_landmark_indices=(),
        heatmap_sigma=1.25,
        min_valid_points=1,
        classification_loss="focal",
        box_loss="smooth_l1",
        box_loss_beta=1.0,
        focal_alpha=0.25,
        focal_gamma=2.0,
        weighting_mode="fixed",
        uncertainty_clamp=4.0,
    ):
        super().__init__()
        self.fi_weight = fi_weight
        self.region_attention_weight = region_attention_weight
        self.region_indices = (tuple(eye_landmark_indices), tuple(mouth_landmark_indices))
        self.heatmap_sigma = float(heatmap_sigma)
        self.min_valid_points = int(min_valid_points)
        self.weighting_mode = str(weighting_mode).strip().casefold()
        if self.weighting_mode not in ("fixed", "uncertainty"):
            raise ValueError("MultiTaskLoss weighting_mode must be 'fixed' or 'uncertainty'.")
        self.uncertainty_clamp = float(uncertainty_clamp)
        if self.heatmap_sigma <= 0 or self.min_valid_points < 1:
            raise ValueError("heatmap_sigma and min_valid_points must be positive.")
        if self.weighting_mode == "uncertainty":
            # Homoscedastic log-variance parameters (Kendall et al., CVPR 2018)
            # for [detection, fatigue_index, eye_mouth].
            self.log_vars = nn.Parameter(torch.zeros(3, dtype=torch.float32))
        self.detection_loss = DetectionLoss(
            classification_loss=classification_loss,
            box_loss=box_loss,
            box_loss_beta=box_loss_beta,
            focal_alpha=focal_alpha,
            focal_gamma=focal_gamma,
        )

    def _region_targets(self, logits, roi_indices, targets):
        target_maps = logits.new_zeros(logits.shape)
        valid_regions = torch.zeros(logits.shape[:2], dtype=torch.bool, device=logits.device)
        size = logits.shape[-1]
        coordinates = torch.arange(size, device=logits.device, dtype=logits.dtype)
        grid_y, grid_x = torch.meshgrid(coordinates, coordinates, indexing="ij")
        sigma_squared = self.heatmap_sigma ** 2

        for roi_index, (batch_index, object_index) in enumerate(roi_indices.tolist()):
            target = targets[batch_index]
            points = target.get("landmarks")
            point_valid = target.get("landmark_point_valid")
            boxes = target["boxes"]
            if points is None or point_valid is None or object_index >= len(points):
                continue
            box = boxes[object_index]
            width = (box[2] - box[0]).clamp_min(1e-6)
            height = (box[3] - box[1]).clamp_min(1e-6)
            roi_xy = torch.stack(
                ((points[object_index, :, 0] - box[0]) / width,
                 (points[object_index, :, 1] - box[1]) / height),
                dim=-1,
            )
            inside = (
                point_valid[object_index]
                & torch.isfinite(roi_xy).all(dim=-1)
                & (roi_xy[:, 0] >= 0.0)
                & (roi_xy[:, 0] <= 1.0)
                & (roi_xy[:, 1] >= 0.0)
                & (roi_xy[:, 1] <= 1.0)
            )
            for region_index, landmark_indices in enumerate(self.region_indices):
                if not landmark_indices:
                    continue
                indices = torch.as_tensor(landmark_indices, device=logits.device, dtype=torch.long)
                indices = indices[indices < roi_xy.shape[0]]
                if indices.numel() == 0:
                    continue
                selected = indices[inside[indices]]
                if selected.numel() < self.min_valid_points:
                    continue
                centers = (roi_xy[selected] * size - 0.5).clamp(0, size - 1)
                delta_x = grid_x.unsqueeze(0) - centers[:, 0, None, None]
                delta_y = grid_y.unsqueeze(0) - centers[:, 1, None, None]
                heatmap = torch.exp(
                    -(delta_x.square() + delta_y.square()) / (2.0 * sigma_squared)
                ).amax(dim=0)
                target_maps[roi_index, region_index] = heatmap
                valid_regions[roi_index, region_index] = True
        return target_maps, valid_regions

    def forward(self, outputs, targets, strides, loss_weights=None):
        losses = self.detection_loss(outputs, targets, strides)
        weights = {
            "detection": 1.0,
            "fatigue_index": self.fi_weight,
            "eye_mouth": self.region_attention_weight,
            **(loss_weights or {}),
        }
        fi_loss = losses["detection"] * 0.0
        eye_loss = losses["detection"] * 0.0
        mouth_loss = losses["detection"] * 0.0
        if "fi_prediction" in outputs:
            fi_predictions = outputs["fi_prediction"]
            roi_indices = outputs["fi_roi_indices"]
            if roi_indices.numel():
                fi_targets = torch.cat([target["fi_values"] for target in targets], dim=0)
                fi_valid = torch.cat([target["fi_valid"] for target in targets], dim=0)
                flat_offsets = torch.tensor(
                    [0] + [len(target["boxes"]) for target in targets[:-1]],
                    device=roi_indices.device,
                    dtype=torch.long,
                ).cumsum(dim=0)
                flat_indices = flat_offsets[roi_indices[:, 0]] + roi_indices[:, 1]
                selected_valid = fi_valid[flat_indices]
                if selected_valid.any():
                    fi_loss = F.smooth_l1_loss(
                        fi_predictions[selected_valid], fi_targets[flat_indices][selected_valid]
                    )

            region_logits = outputs.get("fi_region_logits")
            if region_logits is not None and region_logits.numel() and roi_indices.numel():
                region_targets, region_valid = self._region_targets(region_logits, roi_indices, targets)
                if region_valid.any():
                    element_loss = (
                        region_logits.sigmoid() - region_targets
                    ).square() * (1.0 + 4.0 * region_targets)
                    per_region_loss = element_loss.mean(dim=(-2, -1))
                    region_losses = []
                    for region_index in range(2):
                        valid = region_valid[:, region_index]
                        region_losses.append(
                            per_region_loss[valid, region_index].mean()
                            if valid.any() else region_logits[:, region_index].sum() * 0.0
                        )
                    eye_loss, mouth_loss = region_losses
        region_mean = (eye_loss + mouth_loss) * 0.5
        if self.weighting_mode == "uncertainty":
            log_vars = self.log_vars.clamp(-self.uncertainty_clamp, self.uncertainty_clamp)
            terms = []
            if weights["detection"] > 0:
                s_det = log_vars[0]
                terms.append(torch.exp(-s_det) * losses["detection"] + 0.5 * s_det)
            if weights["fatigue_index"] > 0:
                s_fi = log_vars[1]
                terms.append(0.5 * torch.exp(-s_fi) * fi_loss + 0.5 * s_fi)
            if weights["eye_mouth"] > 0:
                s_reg = log_vars[2]
                terms.append(0.5 * torch.exp(-s_reg) * region_mean + 0.5 * s_reg)
            total = sum(terms) if terms else losses["detection"] * 0.0
        else:
            total = (
                weights["detection"] * losses["detection"]
                + weights["fatigue_index"] * fi_loss
                + weights["eye_mouth"] * region_mean
            )
        return {
            "total": total,
            "detection": losses["detection"],
            "classification": losses["classification"],
            "box_regression": losses["box_regression"],
            "fatigue_index": fi_loss,
            "eye_region": eye_loss,
            "mouth_region": mouth_loss,
            "region_attention": (eye_loss + mouth_loss) * 0.5,
            "positive_count": losses["positive_count"],
        }
