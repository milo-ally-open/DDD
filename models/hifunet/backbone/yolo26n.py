"""Standalone PyTorch implementation of the YOLO26n C2-C5 encoder for HiFUNet.

Implements ``Conv``, ``Bottleneck``, ``C3k``, ``C3k2``, ``SPPF``, ``Attention``,
``PSABlock``, and ``C2PSA`` directly in PyTorch with zero ``ultralytics`` runtime
import. Layer structure and parameter names match ``yolo26n.pt`` layers 0..10,
returning stride-(4, 8, 16, 32) feature maps with widths (64, 128, 128, 256).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import torch
from torch import Tensor, nn


def _autopad(kernel_size: int, padding: int | None = None, dilation: int = 1) -> int:
    if padding is not None:
        return padding
    return dilation * (kernel_size - 1) // 2


class Conv(nn.Module):
    """Standard Conv2d + BatchNorm2d + SiLU/Identity block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 1,
        stride: int = 1,
        padding: int | None = None,
        groups: int = 1,
        dilation: int = 1,
        act: bool = True,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            _autopad(kernel_size, padding, dilation),
            groups=groups,
            dilation=dilation,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels, eps=0.001, momentum=0.03)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        return self.act(self.bn(self.conv(x)))


class Bottleneck(nn.Module):
    """Standard bottleneck with optional residual shortcut."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        shortcut: bool = True,
        groups: int = 1,
        kernel_sizes: tuple[int, int] = (3, 3),
        expansion: float = 0.5,
    ) -> None:
        super().__init__()
        hidden = int(out_channels * expansion)
        self.cv1 = Conv(in_channels, hidden, kernel_sizes[0], 1)
        self.cv2 = Conv(hidden, out_channels, kernel_sizes[1], 1, groups=groups)
        self.add = shortcut and in_channels == out_channels

    def forward(self, x: Tensor) -> Tensor:
        out = self.cv2(self.cv1(x))
        return x + out if self.add else out


class C3k(nn.Module):
    """CSP bottleneck with 3 convolutions and a sequence of inner bottlenecks."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_blocks: int = 2,
        shortcut: bool = True,
        groups: int = 1,
        expansion: float = 0.5,
        kernel_size: int = 3,
    ) -> None:
        super().__init__()
        hidden = int(out_channels * expansion)
        self.cv1 = Conv(in_channels, hidden, 1, 1)
        self.cv2 = Conv(in_channels, hidden, 1, 1)
        self.cv3 = Conv(2 * hidden, out_channels, 1, 1)
        self.m = nn.Sequential(
            *(
                Bottleneck(hidden, hidden, shortcut, groups, kernel_sizes=(kernel_size, kernel_size), expansion=1.0)
                for _ in range(num_blocks)
            )
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), dim=1))


class C3k2(nn.Module):
    """Faster CSP bottleneck with 2 convolutions and optional C3k inner blocks."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_blocks: int = 1,
        c3k: bool = False,
        expansion: float = 0.5,
        groups: int = 1,
        shortcut: bool = True,
    ) -> None:
        super().__init__()
        self.c = int(out_channels * expansion)
        self.cv1 = Conv(in_channels, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + num_blocks) * self.c, out_channels, 1, 1)
        self.m = nn.ModuleList(
            C3k(self.c, self.c, 2, shortcut, groups) if c3k else Bottleneck(self.c, self.c, shortcut, groups)
            for _ in range(num_blocks)
        )

    def forward(self, x: Tensor) -> Tensor:
        chunks = list(self.cv1(x).chunk(2, dim=1))
        chunks.extend(block(chunks[-1]) for block in self.m)
        return self.cv2(torch.cat(chunks, dim=1))


class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast (SPPF) with optional shortcut residual."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 5,
        n: int = 3,
        shortcut: bool = True,
    ) -> None:
        super().__init__()
        hidden = in_channels // 2
        self.cv1 = Conv(in_channels, hidden, 1, 1, act=False)
        self.cv2 = Conv(hidden * (n + 1), out_channels, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=kernel_size, stride=1, padding=kernel_size // 2)
        self.n = n
        self.add = shortcut and in_channels == out_channels

    def forward(self, x: Tensor) -> Tensor:
        pyramid = [self.cv1(x)]
        for _ in range(self.n):
            pyramid.append(self.m(pyramid[-1]))
        out = self.cv2(torch.cat(pyramid, dim=1))
        return out + x if self.add else out


class Attention(nn.Module):
    """Multi-head self-attention with depthwise local positional encoding (PE)."""

    def __init__(self, dim: int, num_heads: int = 2, attn_ratio: float = 0.5) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.key_dim = int(self.head_dim * attn_ratio)
        self.scale = self.key_dim ** -0.5
        nh_kd = self.key_dim * num_heads
        all_dim = dim + nh_kd * 2
        self.qkv = Conv(dim, all_dim, 1, act=False)
        self.proj = Conv(dim, dim, 1, act=False)
        self.pe = Conv(dim, dim, 3, 1, groups=dim, act=False)

    def forward(self, x: Tensor) -> Tensor:
        batch, channels, height, width = x.shape
        tokens = height * width
        qkv = self.qkv(x)
        # Use .reshape() instead of .view() for CUDA channels_last compatibility.
        q, k, v = qkv.reshape(batch, self.num_heads, self.key_dim * 2 + self.head_dim, tokens).split(
            [self.key_dim, self.key_dim, self.head_dim], dim=2
        )
        attn = ((q * self.scale).transpose(-2, -1) @ k).softmax(dim=-1)
        out = (v @ attn.transpose(-2, -1)).reshape(batch, channels, height, width) + self.pe(
            v.reshape(batch, channels, height, width)
        )
        return self.proj(out)


class PSABlock(nn.Module):
    """Position-Sensitive Attention block (Attention + 2-layer Conv FFN)."""

    def __init__(self, dim: int, attn_ratio: float = 0.5, num_heads: int = 2, shortcut: bool = True) -> None:
        super().__init__()
        self.attn = Attention(dim, attn_ratio=attn_ratio, num_heads=num_heads)
        self.ffn = nn.Sequential(
            Conv(dim, dim * 2, 1),
            Conv(dim * 2, dim, 1, act=False),
        )
        self.add = shortcut

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(x) if self.add else self.attn(x)
        x = x + self.ffn(x) if self.add else self.ffn(x)
        return x


class C2PSA(nn.Module):
    """Cross-Stage Partial module with Position-Sensitive Attention blocks."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_blocks: int = 1,
        expansion: float = 0.5,
    ) -> None:
        super().__init__()
        if in_channels != out_channels:
            raise ValueError("C2PSA requires in_channels == out_channels.")
        self.c = int(in_channels * expansion)
        self.cv1 = Conv(in_channels, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, out_channels, 1, 1)
        self.m = nn.Sequential(*(PSABlock(self.c, attn_ratio=0.5, num_heads=max(1, self.c // 64)) for _ in range(num_blocks)))

    def forward(self, x: Tensor) -> Tensor:
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        return self.cv2(torch.cat((a, self.m(b)), dim=1))


class YOLO26nBackbone(nn.Module):
    """Pure-PyTorch YOLO26n encoder returning C2-C5 at strides 4/8/16/32."""

    expected_strides = (4, 8, 16, 32)
    pretrained_url = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt"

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
        pretrained_cache_path: str | None = None,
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

        self.layers = nn.ModuleList([
            Conv(3, 16, 3, 2),                             # 0: P1/2
            Conv(16, 32, 3, 2),                            # 1: P2/4
            C3k2(32, 64, num_blocks=1, c3k=False, expansion=0.25),   # 2: C2 (stride 4)
            Conv(64, 64, 3, 2),                            # 3: P3/8
            C3k2(64, 128, num_blocks=1, c3k=False, expansion=0.25),  # 4: C3 (stride 8)
            Conv(128, 128, 3, 2),                          # 5: P4/16
            C3k2(128, 128, num_blocks=1, c3k=True, expansion=0.5),   # 6: C4 (stride 16)
            Conv(128, 256, 3, 2),                          # 7: P5/32
            C3k2(256, 256, num_blocks=1, c3k=True, expansion=0.5),   # 8
            SPPF(256, 256, kernel_size=5, n=3, shortcut=True),       # 9
            C2PSA(256, 256, num_blocks=1, expansion=0.5),            # 10: C5 (stride 32)
        ])
        self._tap_indices = {2, 4, 6, 10}
        self.out_channels = (64, 128, 128, 256)
        self.out_strides = self.expected_strides
        self.pretrained_loaded = False

        if pretrained:
            cache_file = (
                Path(pretrained_cache_path).expanduser()
                if pretrained_cache_path
                else Path(torch.hub.get_dir()) / "checkpoints" / "yolo26n.pt"
            )
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            if not cache_file.is_file():
                torch.hub.download_url_to_file(self.pretrained_url, str(cache_file), progress=True)
            self._load_file(cache_file, strict_checkpoint)
            self.pretrained_loaded = True
        elif checkpoint_path:
            path = Path(checkpoint_path).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f"YOLO26n checkpoint not found: {path}")
            self._load_file(path, strict_checkpoint)
            self.pretrained_loaded = True

    def _set_input_normalization(self, mean: Sequence[float], std: Sequence[float]) -> None:
        if len(mean) != 3 or len(std) != 3 or any(float(v) <= 0 for v in std):
            raise ValueError("input_mean and input_std must each contain three RGB values; std must be positive.")
        self.register_buffer("input_mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("input_std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)

    def _load_file(self, path: Path, strict: bool) -> None:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(payload, Mapping) and hasattr(payload.get("model"), "state_dict"):
            payload = payload["model"].state_dict()
        self._load_state(payload, strict)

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
