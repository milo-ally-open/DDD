"""Torchvision-backed C2-C5 feature encoders for HiFUNet comparative baselines.

Wraps ``torchvision.models`` implementations of ShuffleNetV2-x2.0, MobileNetV3-Large,
and MNASNet-1.3 without their ImageNet classifier heads, exposing uniform
stride-(4, 8, 16, 32) feature taps, optional input normalization, and ``norm_eval``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import torch
import torchvision.models as tvm
from torch import Tensor, nn


class _TorchvisionBackboneBase(nn.Module):
    """Shared checkpoint loading, input normalization, and BatchNorm freeze logic."""

    expected_strides = (4, 8, 16, 32)

    def __init__(
        self,
        *,
        norm_eval: bool = False,
        normalize_input: bool = False,
        input_mean: Sequence[float] = (0.485, 0.456, 0.406),
        input_std: Sequence[float] = (0.229, 0.224, 0.225),
        strict_checkpoint: bool = False,
        min_loaded_fraction: float = 0.5,
    ) -> None:
        super().__init__()
        self.norm_eval = bool(norm_eval)
        if not 0.0 <= min_loaded_fraction <= 1.0:
            raise ValueError("min_loaded_fraction must be between 0 and 1.")
        self.min_loaded_fraction = float(min_loaded_fraction)
        self.strict_checkpoint = bool(strict_checkpoint)
        self.normalize_input = bool(normalize_input)
        self._set_input_normalization(input_mean, input_std)
        self.out_strides = self.expected_strides
        self.pretrained_loaded = False

    def _set_input_normalization(self, mean: Sequence[float], std: Sequence[float]) -> None:
        if len(mean) != 3 or len(std) != 3 or any(float(v) <= 0 for v in std):
            raise ValueError("input_mean and input_std must each contain three RGB values; std must be positive.")
        self.register_buffer("input_mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("input_std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)

    def _normalize(self, images: Tensor) -> Tensor:
        if not self.normalize_input:
            return images
        return (images - self.input_mean.to(dtype=images.dtype)) / self.input_std.to(dtype=images.dtype)

    def _load_filtered_state(self, payload, label: str, strict: bool) -> None:
        if isinstance(payload, Mapping):
            for key in ("state_dict", "model_state_dict", "model", "ema"):
                if isinstance(payload.get(key), Mapping):
                    payload = payload[key]
                    break
        if not isinstance(payload, Mapping):
            raise TypeError(f"{label} checkpoint must contain a state-dict mapping.")
        target = self.state_dict()
        matched = {}
        for key, value in payload.items():
            name = str(key)
            while name.startswith(("module.", "model.", "backbone.", "encoder.")):
                name = name.split(".", 1)[1]
            if name in target and isinstance(value, Tensor) and target[name].shape == value.shape:
                matched[name] = value
        loaded = sum(target[name].numel() for name in matched) / max(sum(v.numel() for v in target.values()), 1)
        if loaded < self.min_loaded_fraction:
            raise RuntimeError(f"{label} checkpoint matched only {loaded:.1%} of backbone weights.")
        if strict and len(matched) != len(target):
            raise RuntimeError(f"Strict {label} load left {len(target) - len(matched)} tensors unmatched.")
        self.load_state_dict(matched, strict=False)
        self.pretrained_loaded = True

    def _init_from_torchvision(self, tv_model: nn.Module, checkpoint_path: str | None, label: str) -> None:
        if checkpoint_path:
            path = Path(checkpoint_path).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f"{label} checkpoint not found: {path}")
            self._load_filtered_state(torch.load(path, map_location="cpu", weights_only=True), label, self.strict_checkpoint)
        elif self.pretrained_loaded:
            self._load_filtered_state(tv_model.state_dict(), label, self.strict_checkpoint)

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self.norm_eval:
            for layer in self.modules():
                if isinstance(layer, nn.modules.batchnorm._BatchNorm):
                    layer.eval()
        return self


class ShuffleNetV2X2_0(_TorchvisionBackboneBase):
    """ShuffleNetV2 2.0x C2-C5 encoder (strides 4/8/16/32, channels 24/244/488/976)."""

    def __init__(
        self,
        *,
        pretrained: bool = False,
        checkpoint_path: str | None = None,
        norm_eval: bool = False,
        normalize_input: bool = False,
        input_mean: Sequence[float] = (0.485, 0.456, 0.406),
        input_std: Sequence[float] = (0.229, 0.224, 0.225),
        strict_checkpoint: bool = False,
        min_loaded_fraction: float = 0.5,
        pretrained_download_retries: int = 3,
    ) -> None:
        del pretrained_download_retries
        if pretrained and checkpoint_path:
            raise ValueError("Set either pretrained=True or checkpoint_path, not both.")
        super().__init__(
            norm_eval=norm_eval,
            normalize_input=bool(normalize_input or pretrained or checkpoint_path),
            input_mean=input_mean,
            input_std=input_std,
            strict_checkpoint=strict_checkpoint,
            min_loaded_fraction=min_loaded_fraction,
        )
        tv_model = tvm.shufflenet_v2_x2_0(
            weights=tvm.ShuffleNet_V2_X2_0_Weights.IMAGENET1K_V1 if pretrained else None
        )
        self.conv1 = tv_model.conv1
        self.maxpool = tv_model.maxpool
        self.stage2 = tv_model.stage2
        self.stage3 = tv_model.stage3
        self.stage4 = tv_model.stage4
        self.out_channels = (24, 244, 488, 976)
        if pretrained or checkpoint_path:
            self.pretrained_loaded = bool(pretrained)
            self._init_from_torchvision(tv_model, checkpoint_path, "ShuffleNetV2-x2.0")

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        x = self._normalize(images)
        c2 = self.maxpool(self.conv1(x))
        c3 = self.stage2(c2)
        c4 = self.stage3(c3)
        c5 = self.stage4(c4)
        return c2, c3, c4, c5


class MobileNetV3Large(_TorchvisionBackboneBase):
    """MobileNetV3-Large C2-C5 encoder (strides 4/8/16/32, channels 24/40/112/960)."""

    def __init__(
        self,
        *,
        pretrained: bool = False,
        checkpoint_path: str | None = None,
        norm_eval: bool = False,
        normalize_input: bool = False,
        input_mean: Sequence[float] = (0.485, 0.456, 0.406),
        input_std: Sequence[float] = (0.229, 0.224, 0.225),
        strict_checkpoint: bool = False,
        min_loaded_fraction: float = 0.5,
        pretrained_download_retries: int = 3,
    ) -> None:
        del pretrained_download_retries
        if pretrained and checkpoint_path:
            raise ValueError("Set either pretrained=True or checkpoint_path, not both.")
        super().__init__(
            norm_eval=norm_eval,
            normalize_input=bool(normalize_input or pretrained or checkpoint_path),
            input_mean=input_mean,
            input_std=input_std,
            strict_checkpoint=strict_checkpoint,
            min_loaded_fraction=min_loaded_fraction,
        )
        tv_model = tvm.mobilenet_v3_large(
            weights=tvm.MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None
        )
        self.features = nn.Sequential(*list(tv_model.features[:17]))
        self._tap_indices = {3, 6, 12, 16}
        self.out_channels = (24, 40, 112, 960)
        if pretrained or checkpoint_path:
            self.pretrained_loaded = bool(pretrained)
            self._init_from_torchvision(tv_model, checkpoint_path, "MobileNetV3-Large")

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        x = self._normalize(images)
        outputs = []
        for idx, layer in enumerate(self.features):
            x = layer(x)
            if idx in self._tap_indices:
                outputs.append(x)
        return tuple(outputs)  # type: ignore[return-value]


class MNASNet1_3(_TorchvisionBackboneBase):
    """MNASNet 1.3x C2-C5 encoder (strides 4/8/16/32, channels 32/56/128/1280)."""

    def __init__(
        self,
        *,
        pretrained: bool = False,
        checkpoint_path: str | None = None,
        norm_eval: bool = False,
        normalize_input: bool = False,
        input_mean: Sequence[float] = (0.485, 0.456, 0.406),
        input_std: Sequence[float] = (0.229, 0.224, 0.225),
        strict_checkpoint: bool = False,
        min_loaded_fraction: float = 0.5,
        pretrained_download_retries: int = 3,
    ) -> None:
        del pretrained_download_retries
        if pretrained and checkpoint_path:
            raise ValueError("Set either pretrained=True or checkpoint_path, not both.")
        super().__init__(
            norm_eval=norm_eval,
            normalize_input=bool(normalize_input or pretrained or checkpoint_path),
            input_mean=input_mean,
            input_std=input_std,
            strict_checkpoint=strict_checkpoint,
            min_loaded_fraction=min_loaded_fraction,
        )
        tv_model = tvm.mnasnet1_3(
            weights=tvm.MNASNet1_3_Weights.IMAGENET1K_V1 if pretrained else None
        )
        self.layers = nn.Sequential(*list(tv_model.layers[:17]))
        self._tap_indices = {8, 9, 11, 16}
        self.out_channels = (32, 56, 128, 1280)
        if pretrained or checkpoint_path:
            self.pretrained_loaded = bool(pretrained)
            self._init_from_torchvision(tv_model, checkpoint_path, "MNASNet-1.3")

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        x = self._normalize(images)
        outputs = []
        for idx, layer in enumerate(self.layers):
            x = layer(x)
            if idx in self._tap_indices:
                outputs.append(x)
        return tuple(outputs)  # type: ignore[return-value]
