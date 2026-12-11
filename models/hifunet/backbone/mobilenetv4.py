"""MobileNetV4-Conv-Small (Small variant), implemented for C2-C5 detection features.

The stage layout follows the MobileNetV4 paper and public Conv-S block
specification: https://arxiv.org/abs/2404.10518 and
https://github.com/tensorflow/models/blob/master/official/vision/modeling/backbones/mobilenet.py
The detection encoder omits the classifier-only 960-channel projection and
returns C2-C5. It is implemented in native PyTorch and has no ``timm`` runtime
dependency.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch
from torch import Tensor, nn

from .pretrained import load_pretrained_url


def _make_divisible(value: float, divisor: int = 8, minimum: int | None = None) -> int:
    """Round channels to a hardware-friendly divisor, as in MobileNet models."""
    minimum = divisor if minimum is None else minimum
    rounded = max(minimum, int(value + divisor / 2) // divisor * divisor)
    if rounded < 0.9 * value:
        rounded += divisor
    return rounded


def _activation() -> nn.Module:
    return nn.ReLU(inplace=True)


class ConvBNAct(nn.Sequential):
    """Convolution followed by batch normalization and ReLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        groups: int = 1,
    ) -> None:
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=kernel_size // 2,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels, eps=1e-3, momentum=0.01),
            _activation(),
        )


class UniversalInvertedBottleneck(nn.Module):
    """MobileNetV4 UIB with optional input/middle depthwise convolutions."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        expand_ratio: float,
        stride: int = 1,
        start_dw_kernel_size: int = 0,
        middle_dw_kernel_size: int = 0,
        middle_dw_downsample: bool = True,
    ) -> None:
        super().__init__()
        expanded_channels = _make_divisible(in_channels * expand_ratio)
        self.start_dw = (
            ConvBNAct(
                in_channels,
                in_channels,
                start_dw_kernel_size,
                groups=in_channels,
            )
            if start_dw_kernel_size > 0
            else nn.Identity()
        )
        self.expand = ConvBNAct(in_channels, expanded_channels, kernel_size=1)

        middle_stride = stride if middle_dw_downsample else 1
        if middle_dw_kernel_size > 0:
            self.middle_dw = ConvBNAct(
                expanded_channels,
                expanded_channels,
                middle_dw_kernel_size,
                stride=middle_stride,
                groups=expanded_channels,
            )
        else:
            if stride != 1:
                raise ValueError("A strided UIB requires a downsampling depthwise convolution.")
            self.middle_dw = nn.Identity()

        self.project = nn.Sequential(
            nn.Conv2d(expanded_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels, eps=1e-3, momentum=0.01),
        )
        self.use_residual = stride == 1 and in_channels == out_channels

    def forward(self, inputs: Tensor) -> Tensor:
        outputs = self.project(self.middle_dw(self.expand(self.start_dw(inputs))))
        if self.use_residual:
            outputs = outputs + inputs
        return outputs


class MobileNetV4ConvSmall(nn.Module):
    """MobileNetV4-Conv-S feature encoder returning C2, C3, C4, and C5.

    For a 640x640 input the maps have strides 4/8/16/32 and channel widths
    32/64/96/128. ``width_mult`` scales all stage widths while retaining
    channels divisible by eight.
    """

    out_strides = (4, 8, 16, 32)
    pretrained_url = (
        "https://huggingface.co/timm/mobilenetv4_conv_small.e2400_r224_in1k/resolve/main/pytorch_model.bin"
    )

    def __init__(
        self,
        width_mult: float = 1.0,
        norm_eval: bool = False,
        *,
        pretrained: bool = False,
        checkpoint_path: str | None = None,
        pretrained_cache_path: str | None = None,
        pretrained_download_retries: int = 3,
        normalize_input: bool = False,
        input_mean: Sequence[float] = (0.485, 0.456, 0.406),
        input_std: Sequence[float] = (0.229, 0.224, 0.225),
        strict_checkpoint: bool = False,
        min_loaded_fraction: float = 1.0,
    ) -> None:
        super().__init__()
        if pretrained and checkpoint_path:
            raise ValueError("Set either pretrained=True or checkpoint_path, not both.")
        if width_mult <= 0:
            raise ValueError(f"width_mult must be positive, got {width_mult}.")
        if not 0.0 <= min_loaded_fraction <= 1.0:
            raise ValueError("min_loaded_fraction must be between 0 and 1.")
        self.width_mult = float(width_mult)
        self.norm_eval = norm_eval
        self.min_loaded_fraction = float(min_loaded_fraction)
        self.normalize_input = bool(normalize_input or pretrained or checkpoint_path)
        if len(input_mean) != 3 or len(input_std) != 3 or any(float(value) <= 0 for value in input_std):
            raise ValueError("input_mean and input_std must each contain three RGB values; std must be positive.")
        self.register_buffer(
            "input_mean", torch.tensor(input_mean, dtype=torch.float32).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "input_std", torch.tensor(input_std, dtype=torch.float32).view(1, 3, 1, 1), persistent=False
        )

        c32 = _make_divisible(32 * width_mult)
        c64 = _make_divisible(64 * width_mult)
        c96 = _make_divisible(96 * width_mult)
        c128 = _make_divisible(128 * width_mult)

        self.stem = ConvBNAct(3, c32, kernel_size=3, stride=2)
        self.stage2 = nn.Sequential(
            ConvBNAct(c32, c32, kernel_size=3, stride=2),
            ConvBNAct(c32, c32, kernel_size=1),
        )
        self.stage3 = nn.Sequential(
            ConvBNAct(c32, _make_divisible(96 * width_mult), kernel_size=3, stride=2),
            ConvBNAct(_make_divisible(96 * width_mult), c64, kernel_size=1),
        )

        # Conv-S stride-16 stage: ExtraDW, four IB blocks, ConvNeXt-like UIB.
        stage4_specs = (
            (c96, 3.0, 5, 5, 2),
            (c96, 2.0, 0, 3, 1),
            (c96, 2.0, 0, 3, 1),
            (c96, 2.0, 0, 3, 1),
            (c96, 2.0, 0, 3, 1),
            (c96, 4.0, 3, 0, 1),
        )
        stage4: list[nn.Module] = []
        in_channels = c64
        for out_channels, ratio, start_kernel, middle_kernel, stride in stage4_specs:
            stage4.append(
                UniversalInvertedBottleneck(
                    in_channels,
                    out_channels,
                    expand_ratio=ratio,
                    stride=stride,
                    start_dw_kernel_size=start_kernel,
                    middle_dw_kernel_size=middle_kernel,
                )
            )
            in_channels = out_channels
        self.stage4 = nn.Sequential(*stage4)

        # Conv-S stride-32 stage: ExtraDW followed by five IB blocks.
        stage5_specs = (
            (c128, 6.0, 3, 3, 2),
            (c128, 4.0, 5, 5, 1),
            (c128, 4.0, 0, 5, 1),
            (c128, 3.0, 0, 5, 1),
            (c128, 4.0, 0, 3, 1),
            (c128, 4.0, 0, 3, 1),
        )
        stage5: list[nn.Module] = []
        in_channels = c96
        for out_channels, ratio, start_kernel, middle_kernel, stride in stage5_specs:
            stage5.append(
                UniversalInvertedBottleneck(
                    in_channels,
                    out_channels,
                    expand_ratio=ratio,
                    stride=stride,
                    start_dw_kernel_size=start_kernel,
                    middle_dw_kernel_size=middle_kernel,
                )
            )
            in_channels = out_channels
        self.stage5 = nn.Sequential(*stage5)

        self.out_channels = (c32, c64, c96, c128)
        self._initialize_weights()
        self.pretrained_loaded = False
        if pretrained:
            state = load_pretrained_url(
                self.pretrained_url,
                cache_path=pretrained_cache_path,
                retries=pretrained_download_retries,
                file_name="mobilenetv4_conv_small_e2400_r224_in1k.pth",
            )
            if state is None:
                raise RuntimeError(
                    "MobileNetV4 pretrained=True, but the ImageNet checkpoint could not be loaded. "
                    "Training was stopped instead of silently using Kaiming initialization. "
                    "Check network access or set backbone.pretrained_cache_path / backbone.checkpoint_path."
                )
            self._load_pretrained_state(state, strict_checkpoint)
            self.pretrained_loaded = True
        elif checkpoint_path:
            path = Path(checkpoint_path).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f"MobileNetV4-Conv-Small checkpoint not found: {path}")
            self._load_pretrained_state(torch.load(path, map_location="cpu", weights_only=True), strict_checkpoint)
            self.pretrained_loaded = True

    @staticmethod
    def _local_checkpoint_key(name: str) -> str | None:
        """Map timm MobileNetV4-Conv-Small feature keys to this native graph."""
        if name.startswith("conv_stem."):
            return "stem.0." + name.removeprefix("conv_stem.")
        if name.startswith("bn1."):
            return "stem.1." + name.removeprefix("bn1.")

        parts = name.split(".")
        if len(parts) < 4 or parts[0] != "blocks":
            return None
        source_stage = int(parts[1])
        if source_stage > 3:
            return None
        target_stage = f"stage{source_stage + 2}"
        block_index = parts[2]
        component = parts[3]
        rest = parts[4:]
        if component == "conv":
            target = f"{target_stage}.{block_index}.0"
        elif component == "bn1":
            target = f"{target_stage}.{block_index}.1"
        elif component in {"dw_start", "pw_exp", "dw_mid", "pw_proj"}:
            target_component = {
                "dw_start": "start_dw",
                "pw_exp": "expand",
                "dw_mid": "middle_dw",
                "pw_proj": "project",
            }[component]
            if not rest:
                return None
            operation = rest[0]
            if operation == "conv":
                target = f"{target_stage}.{block_index}.{target_component}.0"
            elif operation == "bn":
                target = f"{target_stage}.{block_index}.{target_component}.1"
            else:
                return None
            rest = rest[1:]
        else:
            return None
        return ".".join([target, *rest])

    def _load_pretrained_state(self, checkpoint, strict: bool) -> None:
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            checkpoint = checkpoint["state_dict"]
        if not isinstance(checkpoint, dict):
            raise TypeError("MobileNetV4 checkpoint must contain a state dictionary.")
        target_state = self.state_dict()
        adapted = {}
        for source_name, value in checkpoint.items():
            source_name = str(source_name)
            for prefix in ("module.", "model.", "backbone.", "encoder."):
                if source_name.startswith(prefix):
                    source_name = source_name[len(prefix):]
            target_name = self._local_checkpoint_key(source_name)
            if target_name in target_state and target_state[target_name].shape == value.shape:
                adapted[target_name] = value
        loaded_numel = sum(target_state[key].numel() for key in adapted)
        total_numel = sum(value.numel() for value in target_state.values())
        loaded_fraction = loaded_numel / max(total_numel, 1)
        if loaded_fraction < self.min_loaded_fraction:
            raise RuntimeError(
                f"MobileNetV4 checkpoint loaded {loaded_fraction:.1%} of feature parameters; "
                f"required at least {self.min_loaded_fraction:.1%}."
            )
        missing = sorted(set(target_state) - set(adapted))
        if strict and missing:
            raise RuntimeError(f"MobileNetV4 checkpoint is missing feature keys: {missing[:12]}")
        self.load_state_dict(adapted, strict=False)

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if self.normalize_input:
            images = (images - self.input_mean.to(dtype=images.dtype)) / self.input_std.to(dtype=images.dtype)
        outputs: list[Tensor] = []
        features = self.stem(images)
        for stage in (self.stage2, self.stage3, self.stage4, self.stage5):
            features = stage(features)
            outputs.append(features)
        return outputs[0], outputs[1], outputs[2], outputs[3]

    def train(self, mode: bool = True) -> "MobileNetV4ConvSmall":
        super().train(mode)
        if mode and self.norm_eval:
            for module in self.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()
        return self


__all__ = ["MobileNetV4ConvSmall", "UniversalInvertedBottleneck"]
