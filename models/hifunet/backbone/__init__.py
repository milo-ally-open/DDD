"""Backbone implementations and name-to-constructor factory for HiFUNet."""

from collections.abc import Mapping

from .efficientformerv2 import EfficientFormerV2S1
from .emov2 import EMOv2_5M
from .mnasnet import MNASNet1_3
from .mobilenetv3 import MobileNetV3Large
from .mobileone import MobileOne, MobileOneS0, MobileOneS1, MobileOneS2
from .mobilenetv4 import MobileNetV4ConvSmall, UniversalInvertedBottleneck
from .pvtv2 import PVTv2B0
from .repvit import RepViTM1_1
from .shufflenetv2 import ShuffleNetV2X2_0
from .yolo26n import YOLO26nBackbone


BACKBONE_REGISTRY = {
    "mobilenetv4_small": MobileNetV4ConvSmall,
    "mobilenetv4_conv_small": MobileNetV4ConvSmall,
    "repvit_m1_1": RepViTM1_1,
    "mobileone": MobileOne,
    "mobileone_s0": MobileOneS0,
    "mobileone_s1": MobileOneS1,
    "mobileone_s2": MobileOneS2,
    "emov2_5m": EMOv2_5M,
    "emo2_5m": EMOv2_5M,
    "efficientformerv2_s1": EfficientFormerV2S1,
    "shufflenet_v2_x2_0": ShuffleNetV2X2_0,
    "mobilenet_v3_large": MobileNetV3Large,
    "mnasnet1_3": MNASNet1_3,
    "pvtv2_b0": PVTv2B0,
    "yolo26n": YOLO26nBackbone,
}


def build_backbone(config, **kwargs):
    """Build a HiFUNet backbone from a name or YAML-style mapping.

    Existing flat ``backbone_width_mult`` configs remain supported by the
    ``mobilenetv4_small`` default in :class:`HiFUNet`.
    """
    if isinstance(config, str):
        options = {"name": config}
    elif isinstance(config, Mapping):
        options = dict(config)
    else:
        raise TypeError("backbone must be a name or a mapping with a 'name' entry.")
    name = str(options.pop("name", "")).strip().casefold()
    if not name:
        raise ValueError("backbone.name must be configured.")
    try:
        backbone_class = BACKBONE_REGISTRY[name]
    except KeyError as error:
        available = ", ".join(sorted(BACKBONE_REGISTRY))
        raise ValueError(f"Unknown HiFUNet backbone {name!r}; choose from: {available}.") from error
    options.update(kwargs)

    if backbone_class is MobileNetV4ConvSmall:
        options.setdefault("width_mult", 1.0)
    backbone = backbone_class(**options)
    backbone.backbone_name = name
    return backbone


__all__ = [
    "BACKBONE_REGISTRY",
    "MobileNetV4ConvSmall",
    "UniversalInvertedBottleneck",
    "RepViTM1_1",
    "MobileOne",
    "MobileOneS0",
    "MobileOneS1",
    "MobileOneS2",
    "EMOv2_5M",
    "EfficientFormerV2S1",
    "ShuffleNetV2X2_0",
    "MobileNetV3Large",
    "MNASNet1_3",
    "PVTv2B0",
    "YOLO26nBackbone",
    "build_backbone",
]
