from .box import BOX_LOSS_NAMES, box_regression_loss
from .detection import DetectionLoss
from .multitask import MultiTaskLoss

LOSS_REGISTRY = {
    "detection": DetectionLoss,
    "multitask": MultiTaskLoss,
}


def build_loss(name: str, **kwargs):
    """Build a configured training loss by its registry name."""
    try:
        loss_class = LOSS_REGISTRY[name.lower()]
    except KeyError as error:
        available = ", ".join(sorted(LOSS_REGISTRY))
        raise ValueError(f"Unknown loss {name!r}; choose from: {available}.") from error
    return loss_class(**kwargs)


__all__ = [
    "BOX_LOSS_NAMES",
    "DetectionLoss",
    "MultiTaskLoss",
    "LOSS_REGISTRY",
    "box_regression_loss",
    "build_loss",
]
