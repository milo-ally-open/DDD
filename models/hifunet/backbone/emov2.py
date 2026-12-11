"""EMOv2-5M C2-C5 encoder implemented locally with PyTorch.

The stage recipe and i2RMB/EMOv2 block design follow the official code
(Apache-2.0): https://github.com/zhangzjn/EMOv2 and the EMOv2 paper. Window
partitioning is written with native tensor operations; no timm/einops runtime
dependency is required.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import torch
from torch import Tensor, nn

from .pretrained import load_pretrained_url
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=eps)

    def forward(self, x: Tensor) -> Tensor:
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()


class DropPath(nn.Module):
    """Per-sample stochastic depth used by the official EMOv2 blocks."""

    def __init__(self, probability: float = 0.0) -> None:
        super().__init__()
        self.probability = float(probability)

    def forward(self, x: Tensor) -> Tensor:
        if self.probability == 0.0 or not self.training:
            return x
        keep_probability = 1.0 - self.probability
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep_probability)
        return x * mask / keep_probability


class ConvNormAct(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 1,
        *,
        stride: int = 1,
        groups: int = 1,
        bias: bool = False,
        norm: str = "none",
        activation: str = "none",
    ) -> None:
        padding = kernel_size // 2 if kernel_size > 1 else 0
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=bias)
        ]
        if norm == "bn":
            layers.append(nn.BatchNorm2d(out_channels, eps=1e-6))
        elif norm == "ln":
            layers.append(LayerNorm2d(out_channels))
        elif norm != "none":
            raise ValueError(f"Unsupported EMOv2 normalization {norm!r}.")
        if activation == "silu":
            layers.append(nn.SiLU(inplace=True))
        elif activation == "gelu":
            layers.append(nn.GELU())
        elif activation == "relu":
            layers.append(nn.ReLU(inplace=True))
        elif activation != "none":
            raise ValueError(f"Unsupported EMOv2 activation {activation!r}.")
        super().__init__(*layers)


class HybridWindowAttention(nn.Module):
    """EMOv2 hybrid local/remote window attention (two complementary tilings)."""

    def __init__(
        self,
        channels: int,
        value_channels: int,
        dim_head: int,
        window_size: int,
        bias: bool,
        activation: str,
    ) -> None:
        super().__init__()
        if channels % dim_head:
            raise ValueError(f"EMOv2 channels={channels} must be divisible by dim_head={dim_head}.")
        self.channels = channels
        self.value_channels = value_channels
        self.dim_head = dim_head
        self.window_size = window_size
        self.num_heads = channels // dim_head
        self.scale = dim_head ** -0.5
        self.qk = ConvNormAct(channels, 2 * channels, bias=bias)
        self.value = ConvNormAct(channels, value_channels, bias=bias, activation=activation)

    def _partition(self, x: Tensor, order: str):
        batch, channels, height, width = x.shape
        size = self.window_size
        pad_h, pad_w = (-height) % size, (-width) % size
        x = F.pad(x, (0, pad_w, 0, pad_h))
        padded_h, padded_w = x.shape[-2:]
        rows, cols = padded_h // size, padded_w // size
        if order == "remote":
            x = x.reshape(batch, channels, size, rows, size, cols).permute(0, 3, 5, 1, 2, 4)
        else:
            x = x.reshape(batch, channels, rows, size, cols, size).permute(0, 2, 4, 1, 3, 5)
        return x.reshape(batch * rows * cols, channels, size * size), (height, width, rows, cols)

    @staticmethod
    def _restore(x: Tensor, shape: tuple[int, int, int, int], batch: int, order: str) -> Tensor:
        height, width, rows, cols = shape
        size = int((x.shape[-1]) ** 0.5)
        x = x.reshape(batch, rows, cols, x.shape[1], size, size).permute(0, 3, 1, 4, 2, 5)
        return x.reshape(batch, x.shape[1], rows * size, cols * size)[..., :height, :width]

    def _attend(self, qk: Tensor, values: Tensor, order: str, meta) -> Tensor:
        q, k = qk.chunk(2, dim=1)
        q, _ = self._partition(q, order)
        k, _ = self._partition(k, order)
        v, _ = self._partition(values, order)
        batch_windows, _, tokens = q.shape
        q = q.reshape(batch_windows, self.num_heads, self.dim_head, tokens).transpose(-1, -2)
        k = k.reshape(batch_windows, self.num_heads, self.dim_head, tokens)
        value_dim = self.value_channels // self.num_heads
        v = v.reshape(batch_windows, self.num_heads, value_dim, tokens).transpose(-1, -2)
        attended = ((q @ k) * self.scale).softmax(dim=-1) @ v
        attended = attended.transpose(-1, -2).reshape(batch_windows, self.value_channels, tokens)
        # Reverse window packing without relying on einops.
        h, w, rows, cols = meta
        size = self.window_size
        b = batch_windows // (rows * cols)
        if order == "remote":
            attended = attended.reshape(b, rows, cols, self.value_channels, size, size).permute(0, 3, 4, 1, 5, 2)
            attended = attended.reshape(b, self.value_channels, size * rows, size * cols)
        else:
            attended = attended.reshape(b, rows, cols, self.value_channels, size, size).permute(0, 3, 1, 4, 2, 5)
            attended = attended.reshape(b, self.value_channels, rows * size, cols * size)
        return attended[..., :h, :w]

    def forward(self, x: Tensor) -> Tensor:
        # Remote and close tilings use different token orderings; both attend
        # within non-overlapping windows and their responses are summed.
        qk = self.qk(x)
        values = self.value(x)
        _, meta = self._partition(qk[:, :self.channels], "remote")
        remote = self._attend(qk, values, "remote", meta)
        close = self._attend(qk, values, "close", meta)
        return remote + close


class I2RMB(nn.Module):
    """Improved inverted residual mobile block with optional window attention."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        expansion: float,
        *,
        norm: str,
        activation: str,
        dw_kernel: int,
        stride: int,
        dim_head: int,
        window_size: int,
        use_attention: bool,
        has_skip: bool,
        drop_path: float,
    ) -> None:
        super().__init__()
        self.norm = LayerNorm2d(in_channels) if norm == "ln" else nn.BatchNorm2d(in_channels, eps=1e-6)
        mid_channels = int(in_channels * expansion)
        self.has_skip = bool(in_channels == out_channels and stride == 1 and has_skip)
        if use_attention:
            self.eops = nn.ModuleList([
                HybridWindowAttention(
                    in_channels, mid_channels, dim_head, window_size, bias=True, activation=activation
                )
            ])
        else:
            self.eops = nn.ModuleList([
                ConvNormAct(in_channels, mid_channels, bias=True, activation=activation)
            ])
        # EMOv2 uses LN + GELU after its local depthwise convolution, regardless
        # of the normalization/activation used at the block input.
        self.local = ConvNormAct(
            mid_channels,
            mid_channels,
            dw_kernel,
            stride=stride,
            groups=mid_channels,
            norm="ln",
            activation="gelu",
        )
        self.proj = ConvNormAct(mid_channels, out_channels, norm="none", activation="none")
        self.layer_scale = nn.Parameter(torch.full((1, out_channels, 1, 1), 1e-6))
        self.drop_path = DropPath(drop_path)

    def forward(self, x: Tensor) -> Tensor:
        shortcut = x
        x = self.norm(x)
        eop_outputs = [eop(x) for eop in self.eops]
        x = sum(eop_outputs)
        local = self.local(x)
        x = x + local if self.has_skip else local
        x = self.proj(x) * self.layer_scale
        if self.has_skip:
            x = shortcut + self.drop_path(x)
        return x


class EMOv2_5M(nn.Module):
    """EMOv2-5M feature encoder returning C2-C5 at strides 4/8/16/32."""

    expected_strides = (4, 8, 16, 32)
    pretrained_url = "https://github.com/zhangzjn/data/raw/main/emov2_pretrained_weights/EMOv2_5M_224.pth"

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
        window_size: int = 7,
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
        if len(input_mean) != 3 or len(input_std) != 3 or any(float(v) <= 0 for v in input_std):
            raise ValueError("input_mean and input_std must each contain three RGB values; std must be positive.")
        self.register_buffer("input_mean", torch.tensor(input_mean, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("input_std", torch.tensor(input_std, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)

        depths = (3, 3, 9, 3)
        channels = (48, 72, 160, 288)
        expansions = (2.0, 3.0, 4.0, 4.0)
        norms = ("bn", "bn", "ln", "ln")
        activations = ("silu", "silu", "gelu", "gelu")
        dim_heads = (16, 24, 32, 32)
        self.stage0 = nn.ModuleList([
            ConvNormAct(3, 24, 3, stride=2, bias=True, norm="bn", activation="silu"),
            ConvNormAct(24, 24, 3, groups=24, norm="bn", activation="silu"),
            ConvNormAct(24, 24, 1, bias=False),
        ])
        total_blocks = sum(depths)
        block_index = 0
        for stage_index, depth in enumerate(depths):
            blocks = []
            for block_in_stage in range(depth):
                first = block_in_stage == 0
                stride = 2 if first else 1
                use_attention = not first and stage_index >= 2
                expansion = expansions[stage_index] * (2.0 if first else 1.0)
                blocks.append(I2RMB(
                    24 if stage_index == 0 and first else (channels[stage_index - 1] if first else channels[stage_index]),
                    channels[stage_index],
                    expansion,
                    norm=norms[stage_index],
                    activation=activations[stage_index],
                    dw_kernel=5,
                    stride=stride,
                    dim_head=dim_heads[stage_index],
                    window_size=window_size,
                    use_attention=use_attention,
                    has_skip=not first,
                    drop_path=0.05 * block_index / max(total_blocks - 1, 1),
                ))
                block_index += 1
            setattr(self, f"stage{stage_index + 1}", nn.ModuleList(blocks))
        self.out_channels = channels
        self.out_strides = self.expected_strides
        self.pretrained_loaded = False

        if pretrained:
            state = load_pretrained_url(
                self.pretrained_url,
                cache_path=pretrained_cache_path,
                retries=pretrained_download_retries,
                file_name="EMOv2_5M_224.pth",
            )
            if state is not None:
                self._load_state(state, strict_checkpoint)
                self.pretrained_loaded = True
        elif checkpoint_path:
            path = Path(checkpoint_path).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f"EMOv2-5M checkpoint not found: {path}")
            self._load_state(torch.load(path, map_location="cpu", weights_only=True), strict_checkpoint)

    @staticmethod
    def _local_checkpoint_key(name: str) -> str:
        """Translate the official EMOv2 state-dict names to this file's modules."""
        parts = name.split(".")
        if len(parts) >= 4 and parts[0] == "stage0":
            module_index = int(parts[1])
            component = parts[2]
            module_part = {"conv": "0", "norm": "1", "act": "2"}.get(component)
            if module_part is not None:
                parts = [parts[0], str(module_index), module_part, *parts[3:]]
        if parts[0].startswith("stage") and len(parts) > 2:
            key = ".".join(parts)
            key = key.replace(".ls.gamma", ".layer_scale")
            key = key.replace(".eops.0.net.conv.", ".eops.0.0.")
            key = key.replace(".eops.0.qk.net.conv.", ".eops.0.qk.0.")
            key = key.replace(".eops.0.qk.conv.", ".eops.0.qk.0.")
            key = key.replace(".eops.0.v.net.conv.", ".eops.0.value.0.")
            key = key.replace(".eops.0.v.conv.", ".eops.0.value.0.")
            key = key.replace(".conv_local.conv.", ".local.0.")
            key = key.replace(".conv_local.norm.", ".local.1.norm.")
            key = key.replace(".proj.conv.", ".proj.0.")
            return key
        return ".".join(parts)

    def _load_state(self, payload, strict: bool) -> None:
        if isinstance(payload, Mapping):
            for key in ("state_dict", "model_state_dict", "model", "ema"):
                if isinstance(payload.get(key), Mapping):
                    payload = payload[key]
                    break
        if not isinstance(payload, Mapping):
            raise TypeError("EMOv2 checkpoint must contain a state-dict mapping.")
        target = self.state_dict()
        matched = {}
        for key, value in payload.items():
            name = str(key)
            while name.startswith(("module.", "model.", "backbone.", "encoder.")):
                name = name.split(".", 1)[1]
            local_name = self._local_checkpoint_key(name)
            if local_name in target and isinstance(value, Tensor) and target[local_name].shape == value.shape:
                matched[local_name] = value
        loaded = sum(target[name].numel() for name in matched) / max(sum(v.numel() for v in target.values()), 1)
        if loaded < self.min_loaded_fraction:
            raise RuntimeError(f"EMOv2-5M checkpoint matched only {loaded:.1%} of backbone weights.")
        if strict and len(matched) != len(target):
            raise RuntimeError(f"Strict EMOv2-5M load left {len(target) - len(matched)} tensors unmatched.")
        self.load_state_dict(matched, strict=False)

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        x = images
        if self.normalize_input:
            x = (x - self.input_mean.to(dtype=x.dtype)) / self.input_std.to(dtype=x.dtype)
        for block in self.stage0:
            x = block(x)
        features = []
        for index in range(4):
            for block in getattr(self, f"stage{index + 1}"):
                x = block(x)
            features.append(x)
        return tuple(features)

    def train(self, mode: bool = True) -> "EMOv2_5M":
        super().train(mode)
        if mode and self.norm_eval:
            for layer in self.modules():
                if isinstance(layer, nn.modules.batchnorm._BatchNorm):
                    layer.eval()
        return self
