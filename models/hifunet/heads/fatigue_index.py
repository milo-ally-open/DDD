import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..necks.hmfd import CoordinateAttention


class FatigueIndexHead(nn.Module):
    """Sample face RoIs, predict eye/mouth maps, and regress one FI value."""

    def __init__(
        self,
        in_channels=128,
        hidden_channels=128,
        roi_size=14,
        use_region_attention=True,
        use_coordinate_attention=False,
    ):
        super().__init__()
        self.roi_size = roi_size
        self.use_region_attention = bool(use_region_attention)
        self.use_coordinate_attention = bool(use_coordinate_attention)
        groups = 8 if hidden_channels % 8 == 0 else 1
        self.feature_layers = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, hidden_channels),
            nn.ReLU(inplace=True),
        )
        self.coord_attention = (
            CoordinateAttention(hidden_channels, reduction=8)
            if self.use_coordinate_attention
            else None
        )
        self.region_attention = (
            nn.Conv2d(hidden_channels, 2, kernel_size=1)
            if self.use_region_attention
            else None
        )
        regressor_channels = hidden_channels * (3 if self.use_region_attention else 1)
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(regressor_channels, hidden_channels // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_channels // 2, 1),
        )

    def _sample_rois(self, features: Tensor, boxes_per_image, image_size):
        _, channels, _, _ = features.shape
        input_height, input_width = image_size
        positions = (
            torch.arange(self.roi_size, device=features.device, dtype=features.dtype) + 0.5
        ) / self.roi_size
        roi_features = []
        indices = []

        for batch_index, boxes in enumerate(boxes_per_image):
            boxes = boxes.to(device=features.device, dtype=features.dtype)
            for object_index, box in enumerate(boxes):
                x1, y1, x2, y2 = box
                xs = x1 + positions * (x2 - x1)
                ys = y1 + positions * (y2 - y1)
                grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
                normalized_x = 2.0 * grid_x / input_width - 1.0
                normalized_y = 2.0 * grid_y / input_height - 1.0
                grid = torch.stack((normalized_x, normalized_y), dim=-1).unsqueeze(0)
                roi_features.append(
                    F.grid_sample(
                        features[batch_index : batch_index + 1],
                        grid,
                        mode="bilinear",
                        padding_mode="border",
                        align_corners=False,
                    )
                )
                indices.append((batch_index, object_index))

        if not roi_features:
            empty_features = features.new_empty((0, channels, self.roi_size, self.roi_size))
            empty_indices = torch.empty((0, 2), device=features.device, dtype=torch.long)
            return empty_features, empty_indices
        return (
            torch.cat(roi_features),
            torch.tensor(indices, device=features.device, dtype=torch.long),
        )

    def forward(self, features: Tensor, boxes_per_image, image_size):
        roi_features, roi_indices = self._sample_rois(features, boxes_per_image, image_size)
        if roi_features.shape[0] == 0:
            empty_logits = (
                roi_features.new_empty((0, 2, self.roi_size, self.roi_size))
                if self.use_region_attention else None
            )
            return roi_features.new_empty((0,)), roi_indices, empty_logits

        encoded = self.feature_layers(roi_features)
        if self.coord_attention is not None:
            encoded = self.coord_attention(encoded)
        region_logits = self.region_attention(encoded) if self.region_attention is not None else None
        if region_logits is None:
            descriptors = encoded.mean(dim=(-2, -1))
        else:
            weights = region_logits.flatten(2).softmax(dim=-1).view_as(region_logits)
            local = torch.einsum("nrhw,nchw->nrc", weights, encoded)
            global_descriptor = encoded.mean(dim=(-2, -1)).unsqueeze(1)
            descriptors = torch.cat((global_descriptor, local), dim=1).flatten(1)
        predictions = torch.sigmoid(self.regressor(descriptors)).squeeze(1)
        return predictions, roi_indices, region_logits
