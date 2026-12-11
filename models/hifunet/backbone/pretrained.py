"""Small helpers for downloading optional ImageNet backbone checkpoints."""

from __future__ import annotations

import warnings
from contextlib import nullcontext
from pathlib import Path

import torch


def load_pretrained_url(
    url: str,
    *,
    cache_path: str | Path | None = None,
    retries: int = 3,
    file_name: str | None = None,
    safe_globals: tuple[type, ...] = (),
):
    """Download and deserialize a checkpoint, returning ``None`` on network failure.

    ``retries`` counts retries after the first attempt. The caller decides
    whether a missing checkpoint permits fallback initialization or is fatal.
    Checkpoint/key compatibility errors are handled later and are not swallowed.
    """
    if retries < 0:
        raise ValueError("pretrained download retries must be non-negative")

    target = Path(cache_path).expanduser() if cache_path else None
    model_dir = str(target.parent) if target else None
    selected_name = target.name if target else file_name
    attempts = retries + 1

    for attempt in range(1, attempts + 1):
        try:
            safe_context = torch.serialization.safe_globals(list(safe_globals)) if safe_globals else nullcontext()
            with safe_context:
                return torch.hub.load_state_dict_from_url(
                    url,
                    model_dir=model_dir,
                    map_location="cpu",
                    progress=True,
                    file_name=selected_name,
                    weights_only=True,
                )
        except Exception as error:
            # Remove only this checkpoint file so a truncated download cannot
            # make every subsequent retry fail while reusing the same cache.
            if target is not None and target.is_file():
                try:
                    target.unlink()
                except OSError:
                    pass
            if attempt < attempts:
                warnings.warn(
                    f"Pretrained checkpoint download failed ({attempt}/{attempts}) for {url}: {error}. "
                    f"Retrying ({attempts - attempt} retries left).",
                    RuntimeWarning,
                    stacklevel=2,
                )
            else:
                warnings.warn(
                    f"Pretrained checkpoint download failed after {retries} retries for {url}: {error}. "
                    "No checkpoint was loaded; the backbone decides whether initialization can continue.",
                    RuntimeWarning,
                    stacklevel=2,
                )
    return None


__all__ = ["load_pretrained_url"]
