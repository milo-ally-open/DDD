"""EfficientFormerV2-S1 feature encoder implemented locally with PyTorch.

This file follows Snap Research's EfficientFormerV2 implementation and paper
(Apache-2.0): https://github.com/snap-research/EfficientFormer and
https://arxiv.org/abs/2212.08059. It retains the four-stage S1 recipe and
returns C2-C5 for HiFUNet's decoder. ``image_size`` is explicit because the
relative-attention blocks are parameterized by feature-map resolution.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch
from torch import Tensor, nn

from .pretrained import load_pretrained_url
import torch.nn.functional as F


def _drop_path(x: Tensor, probability: float, training: bool) -> Tensor:
    if probability == 0.0 or not training:
        return x
    keep = 1.0 - probability
    mask_shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    mask = x.new_empty(mask_shape).bernoulli_(keep)
    return x * mask / keep


class DropPath(nn.Module):
    def __init__(self, probability: float = 0.0) -> None:
        super().__init__()
        self.probability = float(probability)

    def forward(self, x: Tensor) -> Tensor:
        return _drop_path(x, self.probability, self.training)


def _relative_bias_index(query_hw: tuple[int, int], key_hw: tuple[int, int], query_stride: int = 1) -> tuple[Tensor, int]:
    """Build the flattened absolute-offset lookup used by the reference model."""
    qh, qw = query_hw
    kh, kw = key_hw
    qy, qx = torch.meshgrid(torch.arange(qh), torch.arange(qw), indexing="ij")
    ky, kx = torch.meshgrid(torch.arange(kh), torch.arange(kw), indexing="ij")
    qpos = torch.stack((qy.flatten() * query_stride, qx.flatten() * query_stride), dim=1)
    kpos = torch.stack((ky.flatten(), kx.flatten()), dim=1)
    offset = (qpos[:, None, :] - kpos[None, :, :]).abs()
    index = offset[..., 0] * kw + offset[..., 1]
    return index, kh * kw


class Attention4D(nn.Module):
    """EfficientFormerV2 spatial attention, optionally with stride-2 queries."""

    def __init__(
        self,
        channels: int,
        resolution: int,
        *,
        key_dim: int = 32,
        num_heads: int = 8,
        attention_ratio: int = 4,
        stride: int | None = None,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.key_dim = key_dim
        self.scale = key_dim ** -0.5
        self.stride = stride
        self.input_resolution = resolution
        self.resolution = math.ceil(resolution / stride) if stride else resolution
        self.token_count = self.resolution ** 2
        value_channels = attention_ratio * key_dim * num_heads
        qk_channels = key_dim * num_heads
        self.stride_conv = (
            nn.Sequential(
                nn.Conv2d(channels, channels, 3, stride=stride, padding=1, groups=channels, bias=True),
                nn.BatchNorm2d(channels),
            )
            if stride else nn.Identity()
        )
        self.upsample = stride
        self.q = nn.Sequential(nn.Conv2d(channels, qk_channels, 1), nn.BatchNorm2d(qk_channels))
        self.k = nn.Sequential(nn.Conv2d(channels, qk_channels, 1), nn.BatchNorm2d(qk_channels))
        self.v = nn.Sequential(nn.Conv2d(channels, value_channels, 1), nn.BatchNorm2d(value_channels))
        self.v_local = nn.Sequential(
            nn.Conv2d(value_channels, value_channels, 3, padding=1, groups=value_channels, bias=True),
            nn.BatchNorm2d(value_channels),
        )
        self.talking_head1 = nn.Conv2d(num_heads, num_heads, 1)
        self.talking_head2 = nn.Conv2d(num_heads, num_heads, 1)
        self.proj = nn.Sequential(nn.GELU(), nn.Conv2d(value_channels, channels, 1), nn.BatchNorm2d(channels))
        self.attention_bias_index, bias_count = _relative_bias_index(
            (self.resolution, self.resolution), (self.resolution, self.resolution)
        )
        self.register_buffer("attention_bias_idxs", self.attention_bias_index, persistent=False)
        self.attention_biases = nn.Parameter(torch.zeros(num_heads, bias_count))

    def forward(self, x: Tensor) -> Tensor:
        batch = x.shape[0]
        original_hw = x.shape[-2:]
        x = self.stride_conv(x)
        q = self.q(x).flatten(2).reshape(batch, self.num_heads, self.key_dim, self.token_count).transpose(-1, -2)
        k = self.k(x).flatten(2).reshape(batch, self.num_heads, self.key_dim, self.token_count)
        v_map = self.v(x)
        value_channels = v_map.shape[1]
        value_dim = value_channels // self.num_heads
        local = self.v_local(v_map)
        v = v_map.flatten(2).reshape(batch, self.num_heads, value_dim, self.token_count).transpose(-1, -2)
        bias = self.attention_biases[:, self.attention_bias_idxs]
        attention = (q @ k) * self.scale + bias.unsqueeze(0)
        attention = self.talking_head1(attention).softmax(dim=-1)
        attention = self.talking_head2(attention)
        attended = (attention @ v).transpose(-1, -2).reshape(batch, value_channels, self.resolution, self.resolution)
        out = self.proj(attended + local)
        if self.upsample:
            out = F.interpolate(out, size=original_hw, mode="bilinear", align_corners=False)
        return out


class Attention4DDownsample(nn.Module):
    """Attention-assisted 2x transition between the last two S1 stages."""

    def __init__(self, in_channels: int, out_channels: int, resolution: int, key_dim: int = 16, num_heads: int = 8):
        super().__init__()
        self.resolution = resolution
        self.output_resolution = math.ceil(resolution / 2)
        self.num_heads = num_heads
        self.key_dim = key_dim
        self.scale = key_dim ** -0.5
        value_channels = 4 * key_dim * num_heads
        qk_channels = key_dim * num_heads
        self.local_query = nn.Conv2d(in_channels, in_channels, 3, stride=2, padding=1, groups=in_channels)
        self.pool_query = nn.AvgPool2d(1, stride=2)
        self.q = nn.Sequential(nn.Conv2d(in_channels, qk_channels, 1), nn.BatchNorm2d(qk_channels))
        self.k = nn.Sequential(nn.Conv2d(in_channels, qk_channels, 1), nn.BatchNorm2d(qk_channels))
        self.v = nn.Sequential(nn.Conv2d(in_channels, value_channels, 1), nn.BatchNorm2d(value_channels))
        self.v_local = nn.Sequential(
            nn.Conv2d(value_channels, value_channels, 3, stride=2, padding=1, groups=value_channels, bias=True),
            nn.BatchNorm2d(value_channels),
        )
        self.proj = nn.Sequential(nn.ReLU(inplace=True), nn.Conv2d(value_channels, out_channels, 1), nn.BatchNorm2d(out_channels))
        self.attention_bias_idxs, bias_count = _relative_bias_index(
            (self.output_resolution, self.output_resolution), (resolution, resolution), query_stride=2
        )
        self.register_buffer("attention_bias_index", self.attention_bias_idxs, persistent=False)
        self.attention_biases = nn.Parameter(torch.zeros(num_heads, bias_count))

    def forward(self, x: Tensor) -> Tensor:
        batch = x.shape[0]
        q = self.q(self.local_query(x) + self.pool_query(x))
        k = self.k(x)
        v_map = self.v(x)
        value_channels = v_map.shape[1]
        value_dim = value_channels // self.num_heads
        local = self.v_local(v_map)
        q = q.flatten(2).reshape(batch, self.num_heads, self.key_dim, -1).transpose(-1, -2)
        k = k.flatten(2).reshape(batch, self.num_heads, self.key_dim, -1)
        v = v_map.flatten(2).reshape(batch, self.num_heads, value_dim, -1).transpose(-1, -2)
        bias = self.attention_biases[:, self.attention_bias_idxs].unsqueeze(0)
        attention = ((q @ k) * self.scale + bias).softmax(dim=-1)
        attended = (attention @ v).transpose(-1, -2).reshape(
            batch, value_channels, self.output_resolution, self.output_resolution
        )
        return self.proj(attended + local)


class EfficientFormerStem(nn.Sequential):
    def __init__(self, out_channels: int) -> None:
        super().__init__(
            nn.Conv2d(3, out_channels // 2, 3, stride=2, padding=1),
            nn.BatchNorm2d(out_channels // 2),
            nn.GELU(),
            nn.Conv2d(out_channels // 2, out_channels, 3, stride=2, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )


class Embedding(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, resolution: int, attention_transition: bool) -> None:
        super().__init__()
        self.attention_transition = attention_transition
        if attention_transition:
            self.attn = Attention4DDownsample(in_channels, out_channels, resolution)
            self.conv = nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1)
            self.bn = nn.BatchNorm2d(out_channels)
        else:
            self.proj = nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1)
            self.norm = nn.BatchNorm2d(out_channels)

    def forward(self, x: Tensor) -> Tensor:
        if self.attention_transition:
            return self.attn(x) + self.bn(self.conv(x))
        return self.norm(self.proj(x))


class Mlp(nn.Module):
    def __init__(self, channels: int, hidden_channels: int, mid_conv: bool = True) -> None:
        super().__init__()
        self.fc1 = nn.Conv2d(channels, hidden_channels, 1)
        self.norm1 = nn.BatchNorm2d(hidden_channels)
        self.act = nn.GELU()
        self.mid = nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1, groups=hidden_channels) if mid_conv else nn.Identity()
        self.mid_norm = nn.BatchNorm2d(hidden_channels) if mid_conv else nn.Identity()
        self.fc2 = nn.Conv2d(hidden_channels, channels, 1)
        self.norm2 = nn.BatchNorm2d(channels)
        self.drop = nn.Dropout(0.0)

    def forward(self, x: Tensor) -> Tensor:
        x = self.act(self.norm1(self.fc1(x)))
        x = self.act(self.mid_norm(self.mid(x)))
        x = self.drop(x)
        return self.drop(self.norm2(self.fc2(x)))


class EfficientFormerFFN(nn.Module):
    def __init__(self, channels: int, expansion: int, layer_scale: float = 1e-5) -> None:
        super().__init__()
        self.mlp = Mlp(channels, int(channels * expansion))
        self.layer_scale = nn.Parameter(layer_scale * torch.ones(channels))
        self.drop_path = DropPath(0.0)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.drop_path(self.layer_scale.view(1, -1, 1, 1) * self.mlp(x))


class EfficientFormerAttentionBlock(nn.Module):
    def __init__(self, channels: int, expansion: int, resolution: int, stride: int | None) -> None:
        super().__init__()
        self.token_mixer = Attention4D(channels, resolution, stride=stride)
        self.mlp = Mlp(channels, int(channels * expansion))
        self.layer_scale_1 = nn.Parameter(1e-5 * torch.ones(channels))
        self.layer_scale_2 = nn.Parameter(1e-5 * torch.ones(channels))
        self.drop_path = DropPath(0.0)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.drop_path(self.layer_scale_1.view(1, -1, 1, 1) * self.token_mixer(x))
        return x + self.drop_path(self.layer_scale_2.view(1, -1, 1, 1) * self.mlp(x))


class EfficientFormerV2S1(nn.Module):
    """EfficientFormerV2-S1 returning four pyramid maps at /4 through /32."""

    expected_strides = (4, 8, 16, 32)
    # Official EfficientFormerV2-S1 checkpoint linked by the Snap Research repo.
    pretrained_url = (
        "https://drive.usercontent.google.com/download?"
        "id=1EKe1vt-3mG7iceVIMaET_DyISzVTJMn8&export=download&confirm=t"
    )

    def __init__(
        self,
        *,
        image_size: int = 640,
        pretrained: bool = False,
        checkpoint_path: str | None = None,
        norm_eval: bool = False,
        normalize_input: bool = False,
        input_mean: Sequence[float] = (0.485, 0.456, 0.406),
        input_std: Sequence[float] = (0.229, 0.224, 0.225),
        strict_checkpoint: bool = False,
        min_loaded_fraction: float = 0.5,
        out_indices: Sequence[int] = (0, 1, 2, 3),
        pretrained_cache_path: str | None = None,
        pretrained_download_retries: int = 3,
    ) -> None:
        super().__init__()
        if pretrained and checkpoint_path:
            raise ValueError("Set either pretrained=True or checkpoint_path, not both.")
        if tuple(out_indices) != (0, 1, 2, 3):
            raise ValueError("EfficientFormerV2-S1 always returns its four C2-C5 stages; out_indices must be [0,1,2,3].")
        if image_size <= 0 or image_size % 32:
            raise ValueError("EfficientFormerV2-S1 image_size must be a positive multiple of 32.")
        self.image_size = int(image_size)
        self.norm_eval = bool(norm_eval)
        if not 0.0 <= min_loaded_fraction <= 1.0:
            raise ValueError("min_loaded_fraction must be between 0 and 1.")
        self.min_loaded_fraction = float(min_loaded_fraction)
        self.normalize_input = bool(normalize_input or pretrained or checkpoint_path)
        if len(input_mean) != 3 or len(input_std) != 3 or any(float(v) <= 0 for v in input_std):
            raise ValueError("input_mean and input_std must each contain three RGB values; std must be positive.")
        self.register_buffer("input_mean", torch.tensor(input_mean, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("input_std", torch.tensor(input_std, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)

        channels = (32, 48, 120, 224)
        depths = (3, 3, 9, 6)
        expansions = ((4, 4, 4), (4, 4, 4), (4, 4, 3, 3, 3, 3, 4, 4, 4), (4, 4, 3, 3, 4, 4))
        self.stem = EfficientFormerStem(channels[0])
        stages = []
        transitions = []
        for index, (width, depth, ratios) in enumerate(zip(channels, depths, expansions)):
            resolution = math.ceil(self.image_size / (2 ** (index + 2)))
            blocks = []
            num_attention_blocks = 2 if index >= 2 else 0
            first_attention = depth - num_attention_blocks
            for block_index in range(depth):
                if block_index >= first_attention:
                    stride = 2 if index == 2 else None
                    blocks.append(EfficientFormerAttentionBlock(width, ratios[block_index], resolution, stride))
                else:
                    blocks.append(EfficientFormerFFN(width, ratios[block_index]))
            stages.append(nn.Sequential(*blocks))
            if index < 3:
                transitions.append(Embedding(width, channels[index + 1], resolution, attention_transition=index >= 2))
        self.stages = nn.ModuleList(stages)
        self.transitions = nn.ModuleList(transitions)
        self.norm = nn.BatchNorm2d(channels[-1])
        self.out_channels = channels
        self.out_strides = self.expected_strides
        self.pretrained_loaded = False
        if pretrained:
            state = load_pretrained_url(
                self.pretrained_url,
                cache_path=pretrained_cache_path,
                retries=pretrained_download_retries,
                file_name="efficientformerv2_s1_official.pth",
                safe_globals=(argparse.Namespace,),
            )
            if state is not None:
                self._load_state(state, strict_checkpoint)
                self.pretrained_loaded = True
        elif checkpoint_path:
            path = Path(checkpoint_path).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f"EfficientFormerV2-S1 checkpoint not found: {path}")
            with torch.serialization.safe_globals([argparse.Namespace]):
                state = torch.load(path, map_location="cpu", weights_only=True)
            self._load_state(state, strict_checkpoint)

    @staticmethod
    def _local_checkpoint_key(name: str) -> str:
        """Map official EfficientFormerV2 names to this local feature-only graph."""
        if name.startswith("stem.conv1.conv."):
            return name.replace("stem.conv1.conv.", "stem.0.", 1)
        if name.startswith("stem.conv1.bn."):
            return name.replace("stem.conv1.bn.", "stem.1.", 1)
        if name.startswith("stem.conv2.conv."):
            return name.replace("stem.conv2.conv.", "stem.3.", 1)
        if name.startswith("stem.conv2.bn."):
            return name.replace("stem.conv2.bn.", "stem.4.", 1)

        # Snap Research's original ImageNet checkpoint numbers blocks and
        # transitions in one flat ``network`` list: stage, transition, stage…
        if name.startswith("patch_embed."):
            return name.replace("patch_embed.", "stem.", 1)
        if name.startswith("network."):
            parts = name.split(".")
            network_index = int(parts[1])
            official_stages = {0: 0, 2: 1, 4: 2, 6: 3}
            official_transitions = {1: 0, 3: 1, 5: 2}
            suffix = ".".join(parts[2:])
            if network_index in official_stages:
                stage_index = official_stages[network_index]
                if suffix.endswith(".layer_scale_2") and (
                    stage_index < 2
                    or (stage_index == 2 and int(parts[2]) < 7)
                    or (stage_index == 3 and int(parts[2]) < 4)
                ):
                    suffix = suffix[:-len("layer_scale_2")] + "layer_scale"
                return f"stages.{stage_index}.{suffix}"
            if network_index in official_transitions:
                aliases = (
                    ("attn.q.local.0.", "attn.local_query."),
                    ("attn.q.proj.0.", "attn.q.0."),
                    ("attn.q.proj.1.", "attn.q.1."),
                )
                for source, target in aliases:
                    if suffix.startswith(source):
                        suffix = target + suffix[len(source):]
                        break
                return f"transitions.{official_transitions[network_index]}.{suffix}"

        if name.startswith("stages."):
            parts = name.split(".")
            stage_index = int(parts[1])
            if parts[2] == "downsample":
                transition = stage_index - 1
                suffix = ".".join(parts[3:])
                aliases = (
                    ("attn.q.local.", "attn.local_query."),
                    ("attn.q.proj.conv.", "attn.q.0."),
                    ("attn.q.proj.bn.", "attn.q.1."),
                    ("attn.k.conv.", "attn.k.0."),
                    ("attn.k.bn.", "attn.k.1."),
                    ("attn.v.conv.", "attn.v.0."),
                    ("attn.v.bn.", "attn.v.1."),
                    ("attn.v_local.conv.", "attn.v_local.0."),
                    ("attn.v_local.bn.", "attn.v_local.1."),
                    ("attn.proj.conv.", "attn.proj.1."),
                    ("attn.proj.bn.", "attn.proj.2."),
                )
                if stage_index == 3 and suffix.startswith("conv.conv."):
                    suffix = suffix.replace("conv.conv.", "conv.", 1)
                elif stage_index == 3 and suffix.startswith("conv.bn."):
                    suffix = suffix.replace("conv.bn.", "bn.", 1)
                elif suffix.startswith("conv.conv."):
                    suffix = suffix.replace("conv.conv.", "proj.", 1)
                elif suffix.startswith("conv.bn."):
                    suffix = suffix.replace("conv.bn.", "norm.", 1)
                for source, target in aliases:
                    if suffix.startswith(source):
                        suffix = target + suffix[len(source):]
                        break
                return f"transitions.{transition}.{suffix}"

            if parts[2] == "blocks":
                block_index = parts[3]
                suffix = ".".join(parts[4:])
                aliases = (
                    ("mlp.fc1.conv.", "mlp.fc1."),
                    ("mlp.fc1.bn.", "mlp.norm1."),
                    ("mlp.mid.conv.", "mlp.mid."),
                    ("mlp.mid.bn.", "mlp.mid_norm."),
                    ("mlp.fc2.conv.", "mlp.fc2."),
                    ("mlp.fc2.bn.", "mlp.norm2."),
                    ("token_mixer.stride_conv.conv.", "token_mixer.stride_conv.0."),
                    ("token_mixer.stride_conv.bn.", "token_mixer.stride_conv.1."),
                    ("token_mixer.q.conv.", "token_mixer.q.0."),
                    ("token_mixer.q.bn.", "token_mixer.q.1."),
                    ("token_mixer.k.conv.", "token_mixer.k.0."),
                    ("token_mixer.k.bn.", "token_mixer.k.1."),
                    ("token_mixer.v.conv.", "token_mixer.v.0."),
                    ("token_mixer.v.bn.", "token_mixer.v.1."),
                    ("token_mixer.v_local.conv.", "token_mixer.v_local.0."),
                    ("token_mixer.v_local.bn.", "token_mixer.v_local.1."),
                    ("token_mixer.proj.conv.", "token_mixer.proj.1."),
                    ("token_mixer.proj.bn.", "token_mixer.proj.2."),
                )
                if suffix.startswith("ls1.gamma"):
                    suffix = suffix.replace("ls1.gamma", "layer_scale_1", 1)
                elif suffix.startswith("ls2.gamma"):
                    block_index_value = int(block_index)
                    is_attention_block = (stage_index == 2 and block_index_value >= 7) or (
                        stage_index == 3 and block_index_value >= 4
                    )
                    target_name = "layer_scale_2" if is_attention_block else "layer_scale"
                    suffix = suffix.replace("ls2.gamma", target_name, 1)
                else:
                    for source, target in aliases:
                        if suffix.startswith(source):
                            suffix = target + suffix[len(source):]
                            break
                return f"stages.{stage_index}.{block_index}.{suffix}"
        return name

    def _load_state(self, payload, strict: bool) -> None:
        if isinstance(payload, Mapping):
            for key in ("state_dict", "model_state_dict", "model", "ema"):
                if isinstance(payload.get(key), Mapping):
                    payload = payload[key]
                    break
        if not isinstance(payload, Mapping):
            raise TypeError("EfficientFormerV2 checkpoint must contain a state-dict mapping.")
        target = self.state_dict()
        matched = {}
        for key, value in payload.items():
            name = str(key)
            while name.startswith(("module.", "model.", "backbone.", "encoder.")):
                name = name.split(".", 1)[1]
            local_name = self._local_checkpoint_key(name)
            if local_name not in target or not isinstance(value, Tensor):
                continue
            target_value = target[local_name]
            if target_value.shape == value.shape:
                matched[local_name] = value
            elif target_value.numel() == value.numel() and "layer_scale" in local_name:
                matched[local_name] = value.reshape(target_value.shape)
            elif (
                local_name.endswith("attention_biases")
                and value.ndim == 2
                and target_value.ndim == 2
                and value.shape[0] == target_value.shape[0]
                and math.isqrt(value.shape[1]) ** 2 == value.shape[1]
                and math.isqrt(target_value.shape[1]) ** 2 == target_value.shape[1]
            ):
                resized = F.interpolate(
                    value.float().reshape(1, value.shape[0], math.isqrt(value.shape[1]), math.isqrt(value.shape[1])),
                    size=(math.isqrt(target_value.shape[1]), math.isqrt(target_value.shape[1])),
                    mode="bicubic",
                    align_corners=False,
                )
                matched[local_name] = resized.reshape_as(target_value).to(dtype=value.dtype)
        loaded = sum(target[name].numel() for name in matched) / max(sum(v.numel() for v in target.values()), 1)
        if loaded < self.min_loaded_fraction:
            raise RuntimeError(f"EfficientFormerV2-S1 checkpoint matched only {loaded:.1%} of backbone weights.")
        if strict and len(matched) != len(target):
            raise RuntimeError(f"Strict EfficientFormerV2-S1 load left {len(target) - len(matched)} tensors unmatched.")
        self.load_state_dict(matched, strict=False)

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if tuple(images.shape[-2:]) != (self.image_size, self.image_size):
            raise ValueError(f"EfficientFormerV2-S1 was configured for {self.image_size}x{self.image_size}, got {tuple(images.shape[-2:])}.")
        x = images
        if self.normalize_input:
            x = (x - self.input_mean.to(dtype=x.dtype)) / self.input_std.to(dtype=x.dtype)
        x = self.stem(x)
        outputs = []
        for index, stage in enumerate(self.stages):
            x = stage(x)
            outputs.append(self.norm(x) if index == len(self.stages) - 1 else x)
            if index < len(self.transitions):
                x = self.transitions[index](x)
        return tuple(outputs)

    def train(self, mode: bool = True) -> "EfficientFormerV2S1":
        super().train(mode)
        if mode and self.norm_eval:
            for layer in self.modules():
                if isinstance(layer, nn.modules.batchnorm._BatchNorm):
                    layer.eval()
        return self
