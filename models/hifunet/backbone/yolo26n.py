"""YOLO26n C2-C5 encoder for HiFUNet.

Extracts layers 0..10 (Conv/C3k2/SPPF/C2PSA) from ``ultralytics`` YOLO26n,
returning stride-(4, 8, 16, 32) feature maps with channel widths (64, 128, 128, 256).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
import shutil

import torch
from torch import Tensor, nn


class YOLO26nBackbone(nn.Module):
    """YOLO26n feature encoder returning C2-C5 at strides 4/8/16/32."""

    expected_strides = (4, 8, 16, 32)

    def __init__(
        self,
        *,
        pretrained: bool = False,
        checkpoint_path: str | None = None,
        norm_eval: bool = False,
        normalize_input: bool = False,
        input_mean: Sequence[float] = (0.0, 0.0, 0.0),
        input_std: Sequence[float] = (1.0, 1.0, 1.0),
        strict_checkpoint: bool = False,
        min_loaded_fraction: float = 0.5,
        pretrained_download_retries: int = 3,
    ) -> None:
        del pretrained_download_retries
        super().__init__()
        if pretrained and checkpoint_path:
            raise ValueError("Set either pretrained=True or checkpoint_path, not both.")
        self.norm_eval = bool(norm_eval)
        if not 0.0 <= min_loaded_fraction <= 1.0:
            raise ValueError("min_loaded_fraction must be between 0 and 1.")
        self.min_loaded_fraction = float(min_loaded_fraction)
        self.normalize_input = bool(normalize_input)
        self._set_input_normalization(input_mean, input_std)

        from ultralytics.nn.tasks import DetectionModel

        det_model = DetectionModel("yolo26n.yaml", nc=80, verbose=False)
        self.layers = nn.ModuleList(list(det_model.model[:11]))
        self._tap_indices = {2, 4, 6, 10}
        self.out_channels = (64, 128, 128, 256)
        self.out_strides = self.expected_strides
        self.pretrained_loaded = False

        if pretrained:
            from ultralytics import YOLO

            cache_dir = Path(torch.hub.get_dir()) / "checkpoints"
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file = cache_dir / "yolo26n.pt"
            yolo_wrapper = YOLO(str(cache_file) if cache_file.is_file() else "yolo26n.pt")
            if not cache_file.is_file() and Path("yolo26n.pt").is_file():
                shutil.move("yolo26n.pt", str(cache_file))
            self._load_state(yolo_wrapper.model.state_dict(), strict_checkpoint)
            self.pretrained_loaded = True
        elif checkpoint_path:
            path = Path(checkpoint_path).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f"YOLO26n checkpoint not found: {path}")
            payload = torch.load(path, map_location="cpu", weights_only=False)
            if isinstance(payload, Mapping) and hasattr(payload.get("model"), "state_dict"):
                payload = payload["model"].state_dict()
            self._load_state(payload, strict_checkpoint)
            self.pretrained_loaded = True

    def _set_input_normalization(self, mean: Sequence[float], std: Sequence[float]) -> None:
        if len(mean) != 3 or len(std) != 3 or any(float(v) <= 0 for v in std):
            raise ValueError("input_mean and input_std must each contain three RGB values; std must be positive.")
        self.register_buffer("input_mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("input_std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)

    def _load_state(self, payload, strict: bool) -> None:
        if isinstance(payload, Mapping):
            for key in ("state_dict", "model_state_dict", "model", "ema"):
                if isinstance(payload.get(key), Mapping):
                    payload = payload[key]
                    break
        if not isinstance(payload, Mapping):
            raise TypeError("YOLO26n checkpoint must contain a state-dict mapping.")
        target = self.state_dict()
        matched = {}
        for key, value in payload.items():
            name = str(key)
            while name.startswith(("module.", "backbone.", "encoder.")):
                name = name.split(".", 1)[1]
            if name.startswith("model."):
                name = "layers." + name[len("model."):]
            if name in target and isinstance(value, Tensor) and target[name].shape == value.shape:
                matched[name] = value
        loaded = sum(target[name].numel() for name in matched) / max(sum(v.numel() for v in target.values()), 1)
        if loaded < self.min_loaded_fraction:
            raise RuntimeError(f"YOLO26n checkpoint matched only {loaded:.1%} of backbone weights.")
        if strict and len(matched) != len(target):
            raise RuntimeError(f"Strict YOLO26n load left {len(target) - len(matched)} tensors unmatched.")
        self.load_state_dict(matched, strict=False)

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        x = images
        if self.normalize_input:
            x = (x - self.input_mean.to(dtype=x.dtype)) / self.input_std.to(dtype=x.dtype)
        outputs = []
        for idx, layer in enumerate(self.layers):
            x = layer(x)
            if idx in self._tap_indices:
                outputs.append(x)
        return tuple(outputs)  # type: ignore[return-value]

    def train(self, mode: bool = True) -> "YOLO26nBackbone":
        super().train(mode)
        if mode and self.norm_eval:
            for layer in self.modules():
                if isinstance(layer, nn.modules.batchnorm._BatchNorm):
                    layer.eval()
        return self
