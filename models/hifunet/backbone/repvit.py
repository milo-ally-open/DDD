"""RepViT-M1.1 C2-C5 encoder implemented locally with PyTorch.

The re-parameterizable depthwise token mixer and channel mixer follow the
THU-MIG reference implementation (Apache-2.0): https://github.com/THU-MIG/RepViT
and the RepViT paper: https://arxiv.org/abs/2307.09283.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Type

import torch
from torch import Tensor, nn

from .pretrained import load_pretrained_url


class ConvNorm(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 1,
        stride: int = 1,
        padding: int = 0,
        groups: int = 1,
        bn_weight_init: float = 1.0,
    ) -> None:
        super().__init__()
        self.add_module("c", nn.Conv2d(in_channels, out_channels, kernel_size, stride,
                                      padding, groups=groups, bias=False))
        self.add_module("bn", nn.BatchNorm2d(out_channels))
        nn.init.constant_(self.bn.weight, bn_weight_init)
        nn.init.zeros_(self.bn.bias)


class SqueezeExcite(nn.Module):
    def __init__(self, channels: int, reduction: float = 0.25) -> None:
        super().__init__()
        reduced = max(8, int(channels * reduction))
        self.conv_reduce = nn.Conv2d(channels, reduced, 1)
        self.act1 = nn.ReLU(inplace=True)
        self.conv_expand = nn.Conv2d(reduced, channels, 1)
        self.gate = nn.Sigmoid()

    def forward(self, x: Tensor) -> Tensor:
        scale = torch.nn.functional.adaptive_avg_pool2d(x, 1)
        scale = self.gate(self.conv_expand(self.act1(self.conv_reduce(scale))))
        return x * scale


class RepVggDepthwise(nn.Module):
    """Parallel 3x3, 1x1, and identity depthwise paths used by RepViT."""

    def __init__(self, channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.conv = ConvNorm(channels, channels, kernel_size, padding=kernel_size // 2, groups=channels)
        self.conv1 = nn.Conv2d(channels, channels, 1, groups=channels, bias=True)
        self.bn = nn.BatchNorm2d(channels)

    def forward(self, x: Tensor) -> Tensor:
        return self.bn(self.conv(x) + self.conv1(x) + x)


class RepViTMLP(nn.Module):
    def __init__(self, channels: int, hidden_channels: int, act_layer: Type[nn.Module]) -> None:
        super().__init__()
        self.conv1 = ConvNorm(channels, hidden_channels)
        self.act = act_layer()
        self.conv2 = ConvNorm(hidden_channels, channels, bn_weight_init=0.0)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv2(self.act(self.conv1(x)))


class RepViTBlock(nn.Module):
    def __init__(self, channels: int, use_se: bool, act_layer: Type[nn.Module], mlp_ratio: float = 2.0) -> None:
        super().__init__()
        self.token_mixer = RepVggDepthwise(channels)
        self.se = SqueezeExcite(channels) if use_se else nn.Identity()
        self.channel_mixer = RepViTMLP(channels, int(channels * mlp_ratio), act_layer)

    def forward(self, x: Tensor) -> Tensor:
        x = self.se(self.token_mixer(x))
        return x + self.channel_mixer(x)


class RepViTStem(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, act_layer: Type[nn.Module]) -> None:
        super().__init__()
        self.conv1 = ConvNorm(in_channels, out_channels // 2, 3, stride=2, padding=1)
        self.act1 = act_layer()
        self.conv2 = ConvNorm(out_channels // 2, out_channels, 3, stride=2, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv2(self.act1(self.conv1(x)))


class RepViTDownsample(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, act_layer: Type[nn.Module]) -> None:
        super().__init__()
        self.pre_block = RepViTBlock(in_channels, use_se=False, act_layer=act_layer)
        self.spatial_downsample = ConvNorm(
            in_channels, in_channels, 3, stride=2, padding=1, groups=in_channels
        )
        self.channel_downsample = ConvNorm(in_channels, out_channels)
        self.ffn = RepViTMLP(out_channels, out_channels * 2, act_layer)

    def forward(self, x: Tensor) -> Tensor:
        x = self.channel_downsample(self.spatial_downsample(self.pre_block(x)))
        return x + self.ffn(x)


class RepViTStage(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        depth: int,
        downsample: bool,
        act_layer: Type[nn.Module],
    ) -> None:
        super().__init__()
        self.downsample = (
            RepViTDownsample(in_channels, out_channels, act_layer)
            if downsample
            else nn.Identity()
        )
        # The official stage alternates SE and identity blocks, starting with SE.
        self.blocks = nn.Sequential(*[
            RepViTBlock(out_channels, use_se=(index % 2 == 0), act_layer=act_layer)
            for index in range(depth)
        ])

    def forward(self, x: Tensor) -> Tensor:
        return self.blocks(self.downsample(x))


class RepViTM1_1(nn.Module):
    """RepViT-M1.1 feature encoder; returns C2-C5 at strides 4/8/16/32."""

    expected_strides = (4, 8, 16, 32)
    pretrained_url = "https://github.com/THU-MIG/RepViT/releases/download/v1.0/repvit_m1_1_distill_450e.pth"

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
        pretrained_cache_path: str | None = None,
        pretrained_download_retries: int = 3,
    ) -> None:
        super().__init__()
        if pretrained and checkpoint_path:
            raise ValueError("Set either pretrained=True or checkpoint_path, not both.")
        self.norm_eval = bool(norm_eval)
        if not 0.0 <= min_loaded_fraction <= 1.0:
            raise ValueError("min_loaded_fraction must be between 0 and 1.")
        self.min_loaded_fraction = float(min_loaded_fraction)
        self.normalize_input = bool(normalize_input or pretrained or checkpoint_path)
        self._set_input_normalization(input_mean, input_std)
        widths = (64, 128, 256, 512)
        depths = (2, 2, 12, 2)
        self.stem = RepViTStem(3, widths[0], nn.GELU)
        self.stages = nn.ModuleList([
            RepViTStage(widths[0], widths[0], depths[0], False, nn.GELU),
            RepViTStage(widths[0], widths[1], depths[1], True, nn.GELU),
            RepViTStage(widths[1], widths[2], depths[2], True, nn.GELU),
            RepViTStage(widths[2], widths[3], depths[3], True, nn.GELU),
        ])
        self.out_channels = widths
        self.out_strides = self.expected_strides
        self.pretrained_loaded = False
        if pretrained:
            state = load_pretrained_url(
                self.pretrained_url,
                cache_path=pretrained_cache_path,
                retries=pretrained_download_retries,
                file_name="repvit_m1_1_distill_450e.pth",
            )
            if state is not None:
                self._load_state(state, strict_checkpoint)
                self.pretrained_loaded = True
        elif checkpoint_path:
            path = Path(checkpoint_path).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f"RepViT-M1.1 checkpoint not found: {path}")
            self._load_state(torch.load(path, map_location="cpu", weights_only=True), strict_checkpoint)

    def _set_input_normalization(self, mean: Sequence[float], std: Sequence[float]) -> None:
        if len(mean) != 3 or len(std) != 3 or any(float(v) <= 0 for v in std):
            raise ValueError("input_mean and input_std must each contain three RGB values; std must be positive.")
        self.register_buffer("input_mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("input_std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)

    @staticmethod
    def _local_checkpoint_key(name: str) -> str:
        """Translate the released RepViT ``features`` layout to local stages."""
        if not name.startswith("features."):
            return name
        parts = name.split(".")
        feature_index = int(parts[1])
        suffix = ".".join(parts[2:])

        if feature_index == 0:
            if suffix.startswith("0."):
                return "stem.conv1." + suffix[2:]
            if suffix.startswith("2."):
                return "stem.conv2." + suffix[2:]
            return name

        block_lookup = {
            1: (0, 0), 2: (0, 1),
            5: (1, 0), 6: (1, 1),
            **{index: (2, index - 9) for index in range(9, 21)},
            23: (3, 0), 24: (3, 1),
        }
        pre_block_lookup = {3: 1, 7: 2, 21: 3}
        downsample_lookup = {4: 1, 8: 2, 22: 3}

        if feature_index in block_lookup:
            stage_index, block_index = block_lookup[feature_index]
            aliases = (
                ("token_mixer.0.conv.", "token_mixer.conv."),
                ("token_mixer.0.conv1.", "token_mixer.conv1."),
                ("token_mixer.0.bn.", "token_mixer.bn."),
                ("token_mixer.1.fc1.", "se.conv_reduce."),
                ("token_mixer.1.fc2.", "se.conv_expand."),
                ("channel_mixer.m.0.", "channel_mixer.conv1."),
                ("channel_mixer.m.2.", "channel_mixer.conv2."),
            )
            for source, target in aliases:
                if suffix.startswith(source):
                    suffix = target + suffix[len(source):]
                    break
            return f"stages.{stage_index}.blocks.{block_index}.{suffix}"

        if feature_index in pre_block_lookup:
            stage_index = pre_block_lookup[feature_index]
            aliases = (
                ("token_mixer.0.conv.", "token_mixer.conv."),
                ("token_mixer.0.conv1.", "token_mixer.conv1."),
                ("token_mixer.0.bn.", "token_mixer.bn."),
                ("channel_mixer.m.0.", "channel_mixer.conv1."),
                ("channel_mixer.m.2.", "channel_mixer.conv2."),
            )
            for source, target in aliases:
                if suffix.startswith(source):
                    suffix = target + suffix[len(source):]
                    break
            return f"stages.{stage_index}.downsample.pre_block.{suffix}"

        if feature_index in downsample_lookup:
            stage_index = downsample_lookup[feature_index]
            aliases = (
                ("token_mixer.0.", "spatial_downsample."),
                ("token_mixer.2.", "channel_downsample."),
                ("channel_mixer.m.0.", "ffn.conv1."),
                ("channel_mixer.m.2.", "ffn.conv2."),
            )
            for source, target in aliases:
                if suffix.startswith(source):
                    suffix = target + suffix[len(source):]
                    break
            return f"stages.{stage_index}.downsample.{suffix}"
        return name

    def _load_state(self, payload, strict: bool) -> None:
        if isinstance(payload, Mapping):
            for key in ("state_dict", "model_state_dict", "model", "ema"):
                if isinstance(payload.get(key), Mapping):
                    payload = payload[key]
                    break
        if not isinstance(payload, Mapping):
            raise TypeError("RepViT checkpoint must contain a state-dict mapping.")
        target = self.state_dict()
        matched = {}
        for key, value in payload.items():
            name = str(key)
            while name.startswith(("module.", "model.", "backbone.", "encoder.")):
                name = name.split(".", 1)[1]
            name = self._local_checkpoint_key(name)
            if name in target and isinstance(value, Tensor) and target[name].shape == value.shape:
                matched[name] = value
        loaded = sum(target[name].numel() for name in matched) / max(sum(v.numel() for v in target.values()), 1)
        if loaded < self.min_loaded_fraction:
            raise RuntimeError(f"RepViT-M1.1 checkpoint matched only {loaded:.1%} of backbone weights.")
        if strict and len(matched) != len(target):
            raise RuntimeError(f"Strict RepViT-M1.1 load left {len(target) - len(matched)} tensors unmatched.")
        self.load_state_dict(matched, strict=False)

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        x = images
        if self.normalize_input:
            x = (x - self.input_mean.to(dtype=x.dtype)) / self.input_std.to(dtype=x.dtype)
        x = self.stem(x)
        features = []
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        return tuple(features)

    def train(self, mode: bool = True) -> "RepViTM1_1":
        super().train(mode)
        if mode and self.norm_eval:
            for layer in self.modules():
                if isinstance(layer, nn.modules.batchnorm._BatchNorm):
                    layer.eval()
        return self
