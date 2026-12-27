import torch
from torch import Tensor, nn

from .backbone import build_backbone
from .heads import FaceDetectionHead, FatigueIndexHead
from .necks import HierarchicalMultiScaleFusionDecoder


class HiFUNet(nn.Module):
    """Configurable C2-C5 encoder, HMFD decoder, and face/FI heads."""

    def __init__(
        self,
        num_classes: int = 2,
        fusion_channels: int = 64,
        roi_size: int = 14,
        norm_eval: bool = False,
        with_fi: bool = True,
        backbone_width_mult: float = 1.0,
        backbone=None,
        skip_attention: bool = True,
        skip_attention_levels=("P2", "P3"),
        coordinate_attention_levels=(),
        eca_levels=(),
        simam_levels=(),
        upsample_type: str = "bilinear",
        upsample_levels=None,
        dysample_groups: int = 4,
        dysample_style: str = "lp",
        dysample_dyscope: bool = True,
        fusion_mode: str = "concat",
        bidirectional_fusion: bool = False,
        use_skip_connections: bool = True,
        use_region_attention: bool = True,
        fi_coordinate_attention: bool = False,
        head_channels: int | None = None,
    ) -> None:
        super().__init__()
        if backbone is None:
            # Keep compatibility with existing YAML files that use the former
            # flat backbone_width_mult option.
            backbone_config = {
                "name": "mobilenetv4_small",
                "width_mult": backbone_width_mult,
            }
        elif isinstance(backbone, str):
            backbone_config = {"name": backbone}
        else:
            backbone_config = dict(backbone)
        backbone_config.setdefault("norm_eval", norm_eval)
        self.backbone = build_backbone(backbone_config)
        # Keep the `neck` attribute for checkpoint key compatibility.
        self.neck = HierarchicalMultiScaleFusionDecoder(
            in_channels=self.backbone.out_channels,
            fusion_channels=fusion_channels,
            skip_attention_levels=skip_attention_levels if skip_attention else (),
            coordinate_attention_levels=coordinate_attention_levels,
            eca_levels=eca_levels,
            simam_levels=simam_levels,
            upsample_type=upsample_type,
            upsample_levels=upsample_levels,
            dysample_groups=dysample_groups,
            dysample_style=dysample_style,
            dysample_dyscope=dysample_dyscope,
            fusion_mode=fusion_mode,
            bidirectional_fusion=bidirectional_fusion,
            use_skip_connections=use_skip_connections,
        )
        resolved_head_channels = int(head_channels) if head_channels is not None else fusion_channels
        self.roi_size = roi_size
        self.backbone_name = getattr(self.backbone, "backbone_name", type(self.backbone).__name__)
        self.out_channels = (fusion_channels,) * len(self.backbone.out_channels)
        self.out_strides = self.backbone.out_strides
        self.face_detection_head = FaceDetectionHead(
            in_channels=fusion_channels,
            hidden_channels=resolved_head_channels,
            num_classes=num_classes,
        )
        self.fatigue_index_head = (
            FatigueIndexHead(
                in_channels=fusion_channels,
                hidden_channels=resolved_head_channels,
                roi_size=roi_size,
                use_region_attention=use_region_attention,
                use_coordinate_attention=fi_coordinate_attention,
            )
            if with_fi
            else None
        )

    def forward(self, images: Tensor, face_boxes=None) -> dict:
        backbone_features = self.backbone(images)
        fused_features = self.neck(backbone_features)
        outputs = {
            "backbone_features": backbone_features,
            "fused_features": fused_features,
            "detection": self.face_detection_head(fused_features),
        }
        if face_boxes is not None and self.fatigue_index_head is not None:
            fi_prediction, fi_roi_indices, fi_region_logits = self.fatigue_index_head(
                fused_features[0], face_boxes, images.shape[-2:]
            )
            outputs["fi_prediction"] = fi_prediction
            outputs["fi_roi_indices"] = fi_roi_indices
            if fi_region_logits is not None:
                outputs["fi_region_logits"] = fi_region_logits
        return outputs

    def predict_fatigue_index(self, features: Tensor, face_boxes, image_size):
        """Predict FI for caller-supplied boxes using already-computed features."""
        if self.fatigue_index_head is None:
            return features.new_empty((0,)), torch.empty(
                (0, 2), device=features.device, dtype=torch.long
            )
        predictions, roi_indices, _ = self.fatigue_index_head(features, face_boxes, image_size)
        return predictions, roi_indices
