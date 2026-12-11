from .hifunet import HiFUNet

MODEL_REGISTRY = {
    "hifunet": HiFUNet,
}


def build_model(name: str, **kwargs):
    """Build a model package by its registry name."""
    try:
        model_class = MODEL_REGISTRY[name.lower()]
    except KeyError as error:
        available = ", ".join(sorted(MODEL_REGISTRY))
        raise ValueError(f"Unknown model {name!r}; choose from: {available}.") from error
    return model_class(**kwargs)


__all__ = ["HiFUNet", "MODEL_REGISTRY", "build_model"]
