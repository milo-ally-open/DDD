"""Configurable MobileOne feature backbones (S0/S1/S2 and depth-pruned variants).

Block layout follows Apple's reference implementation:
https://github.com/apple/ml-mobileone (Apache-2.0), and the MobileOne paper
https://arxiv.org/abs/2206.04040. Each stage supports train-time multi-branch
over-parameterization that can be fused cleanly via ``reparameterize()`` for edge
inference.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import torch
from torch import Tensor, nn

from .pretrained import load_pretrained_url
import torch.nn.functional as F


class SqueezeExcite(nn.Module):
    """Compact channel-wise squeeze-and-excitation block used in deep MobileOne variants."""

    def __init__(self, channels: int, reduction: float = 0.0625) -> None:
        super().__init__()
        reduced = max(1, int(channels * reduction))
        self.reduce = nn.Conv2d(channels, reduced, 1)
        self.expand = nn.Conv2d(reduced, channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        scale = F.adaptive_avg_pool2d(x, 1)
        scale = torch.sigmoid(self.expand(F.relu(self.reduce(scale), inplace=True)))
        return x * scale


class MobileOneBlock(nn.Module):
    """Train-time multi-branch MobileOne block with optional deploy fusion."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        groups: int = 1,
        inference_mode: bool = False,
        use_se: bool = False,
        num_conv_branches: int = 1,
    ) -> None:
        super().__init__()
        self.inference_mode = inference_mode
        self.groups = groups
        self.stride = stride
        self.kernel_size = kernel_size
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.se = SqueezeExcite(out_channels) if use_se else nn.Identity()
        self.activation = nn.ReLU(inplace=True)
        if inference_mode:
            self.reparam_conv = nn.Conv2d(
                in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=True
            )
            return

        self.rbr_skip = nn.BatchNorm2d(in_channels) if out_channels == in_channels and stride == 1 else None
        self.rbr_conv = nn.ModuleList(self._conv_bn(kernel_size, padding) for _ in range(num_conv_branches))
        self.rbr_scale = self._conv_bn(1, 0) if kernel_size > 1 else None

    def _conv_bn(self, kernel_size: int, padding: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(
                self.in_channels,
                self.out_channels,
                kernel_size,
                stride=self.stride,
                padding=padding,
                groups=self.groups,
                bias=False,
            ),
            nn.BatchNorm2d(self.out_channels),
        )

    def forward(self, x: Tensor) -> Tensor:
        if self.inference_mode:
            return self.activation(self.se(self.reparam_conv(x)))
        out = sum((branch(x) for branch in self.rbr_conv), start=0)
        if self.rbr_scale is not None:
            out = out + self.rbr_scale(x)
        if self.rbr_skip is not None:
            out = out + self.rbr_skip(x)
        return self.activation(self.se(out))

    @staticmethod
    def _fuse_conv_bn(branch: nn.Sequential) -> tuple[Tensor, Tensor]:
        conv, bn = branch[0], branch[1]
        scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        kernel = conv.weight * scale.reshape(-1, 1, 1, 1)
        bias = bn.bias - bn.running_mean * scale
        return kernel, bias

    def _fuse_identity(self) -> tuple[Tensor | int, Tensor | int]:
        if self.rbr_skip is None:
            return 0, 0
        bn = self.rbr_skip
        channels_per_group = self.in_channels // self.groups
        kernel = torch.zeros(
            (self.out_channels, channels_per_group, self.kernel_size, self.kernel_size),
            device=bn.weight.device,
            dtype=bn.weight.dtype,
        )
        center = self.kernel_size // 2
        for channel in range(self.out_channels):
            kernel[channel, channel % channels_per_group, center, center] = 1
        scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        return kernel * scale.reshape(-1, 1, 1, 1), bn.bias - bn.running_mean * scale

    @torch.no_grad()
    def reparameterize(self) -> None:
        """Fold conv/BN/identity branches into one convolution for deployment."""
        if self.inference_mode:
            return
        kernels, biases = zip(*(self._fuse_conv_bn(branch) for branch in self.rbr_conv))
        kernel = sum(kernels)
        bias = sum(biases)
        if self.rbr_scale is not None:
            scale_kernel, scale_bias = self._fuse_conv_bn(self.rbr_scale)
            pad = self.kernel_size // 2
            kernel = kernel + F.pad(scale_kernel, (pad, pad, pad, pad))
            bias = bias + scale_bias
        identity_kernel, identity_bias = self._fuse_identity()
        kernel = kernel + identity_kernel
        bias = bias + identity_bias
        conv = self.rbr_conv[0][0]
        self.reparam_conv = nn.Conv2d(
            conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride,
            conv.padding, groups=conv.groups, bias=True,
        ).to(device=kernel.device, dtype=kernel.dtype)
        self.reparam_conv.weight.copy_(kernel)
        self.reparam_conv.bias.copy_(bias)
        del self.rbr_conv, self.rbr_scale
        if self.rbr_skip is not None:
            del self.rbr_skip
        self.inference_mode = True


MOBILEONE_VARIANTS = {
    "s0": {
        "depths": (2, 8, 10, 1),
        "widths": (0.75, 1.0, 1.25, 2.0),
        "num_conv_branches": 4,
        "use_se": False,
        "pretrained_url": "https://docs-assets.developer.apple.com/ml-research/datasets/mobileone/mobileone_s0_unfused.pth.tar",
        "cache_file": "mobileone_s0_unfused.pth.tar",
    },
    "s1": {
        "depths": (2, 8, 10, 1),
        "widths": (1.5, 1.5, 2.0, 2.5),
        "num_conv_branches": 1,
        "use_se": False,
        "pretrained_url": "https://docs-assets.developer.apple.com/ml-research/datasets/mobileone/mobileone_s1_unfused.pth.tar",
        "cache_file": "mobileone_s1_unfused.pth.tar",
    },
    "s2": {
        "depths": (2, 8, 10, 1),
        "widths": (1.5, 2.0, 2.5, 4.0),
        "num_conv_branches": 1,
        "use_se": False,
        "pretrained_url": "https://docs-assets.developer.apple.com/ml-research/datasets/mobileone/mobileone_s2_unfused.pth.tar",
        "cache_file": "mobileone_s2_unfused.pth.tar",
    },
}


class MobileOne(nn.Module):
    """Configurable MobileOne (S0/S1/S2 or depth-pruned variants) returning C2-C5."""

    expected_strides = (4, 8, 16, 32)
    pretrained_url = MOBILEONE_VARIANTS["s2"]["pretrained_url"]

    def __init__(
        self,
        *,
        variant: str = "s2",
        stage_depths: Sequence[int] | None = None,
        widths: Sequence[float] | None = None,
        num_conv_branches: int | None = None,
        pretrained: bool = False,
        checkpoint_path: str | None = None,
        norm_eval: bool = False,
        inference_mode: bool = False,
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
        variant_key = str(variant).strip().casefold()
        if variant_key not in MOBILEONE_VARIANTS:
            raise ValueError(f"Unsupported MobileOne variant {variant!r}; choose from {sorted(MOBILEONE_VARIANTS)}.")
        spec = MOBILEONE_VARIANTS[variant_key]
        self.variant = variant_key
        self.pretrained_url = spec["pretrained_url"]
        self.norm_eval = bool(norm_eval)
        if not 0.0 <= min_loaded_fraction <= 1.0:
            raise ValueError("min_loaded_fraction must be between 0 and 1.")
        self.min_loaded_fraction = float(min_loaded_fraction)
        self.normalize_input = bool(normalize_input or pretrained or checkpoint_path)
        self._set_input_normalization(input_mean, input_std)

        resolved_depths = tuple(int(d) for d in (stage_depths if stage_depths is not None else spec["depths"]))
        resolved_widths = tuple(float(w) for w in (widths if widths is not None else spec["widths"]))
        if len(resolved_depths) != 4 or any(d < 1 for d in resolved_depths):
            raise ValueError("MobileOne stage_depths must contain 4 positive integers.")
        if len(resolved_widths) != 4 or any(w <= 0 for w in resolved_widths):
            raise ValueError("MobileOne widths must contain 4 positive floats.")
        resolved_branches = int(num_conv_branches if num_conv_branches is not None else spec["num_conv_branches"])

        self.in_planes = min(64, int(64 * resolved_widths[0]))
        self.stage0 = MobileOneBlock(
            3, self.in_planes, 3, stride=2, padding=1,
            inference_mode=inference_mode, num_conv_branches=resolved_branches,
        )
        self.stage1 = self._make_stage(int(64 * resolved_widths[0]), resolved_depths[0], inference_mode, resolved_branches)
        self.stage2 = self._make_stage(int(128 * resolved_widths[1]), resolved_depths[1], inference_mode, resolved_branches)
        self.stage3 = self._make_stage(int(256 * resolved_widths[2]), resolved_depths[2], inference_mode, resolved_branches)
        self.stage4 = self._make_stage(int(512 * resolved_widths[3]), resolved_depths[3], inference_mode, resolved_branches)
        self.out_channels = (
            int(64 * resolved_widths[0]),
            int(128 * resolved_widths[1]),
            int(256 * resolved_widths[2]),
            int(512 * resolved_widths[3]),
        )
        self.out_strides = self.expected_strides
        self.pretrained_loaded = False

        if pretrained:
            state = load_pretrained_url(
                self.pretrained_url,
                cache_path=pretrained_cache_path,
                retries=pretrained_download_retries,
                file_name=spec["cache_file"],
            )
            if state is not None:
                self._load_state(state, strict_checkpoint)
                self.pretrained_loaded = True
        elif checkpoint_path:
            path = Path(checkpoint_path).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f"MobileOne-{variant_key.upper()} checkpoint not found: {path}")
            self._load_state(torch.load(path, map_location="cpu", weights_only=True), strict_checkpoint)
            self.pretrained_loaded = True

    def _set_input_normalization(self, mean: Sequence[float], std: Sequence[float]) -> None:
        if len(mean) != 3 or len(std) != 3 or any(float(v) <= 0 for v in std):
            raise ValueError("input_mean and input_std must each contain three RGB values; std must be positive.")
        self.register_buffer("input_mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("input_std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)

    def _make_stage(self, planes: int, num_blocks: int, inference_mode: bool, num_conv_branches: int = 1) -> nn.Sequential:
        blocks = []
        strides = [2] + [1] * (num_blocks - 1)
        for stride in strides:
            blocks.append(MobileOneBlock(self.in_planes, self.in_planes, 3, stride, 1,
                                         groups=self.in_planes, inference_mode=inference_mode,
                                         num_conv_branches=num_conv_branches))
            blocks.append(MobileOneBlock(self.in_planes, planes, 1, 1, 0,
                                         inference_mode=inference_mode,
                                         num_conv_branches=num_conv_branches))
            self.in_planes = planes
        return nn.Sequential(*blocks)

    @staticmethod
    def _local_checkpoint_key(name: str) -> str:
        """Map Apple's named Conv/BN branches to local sequential branches."""
        parts = name.split(".")
        for branch in ("rbr_conv", "rbr_scale"):
            if branch not in parts:
                continue
            index = parts.index(branch)
            branch_part = index + (2 if branch == "rbr_conv" else 1)
            if branch_part < len(parts):
                if parts[branch_part] == "conv":
                    parts[branch_part] = "0"
                elif parts[branch_part] == "bn":
                    parts[branch_part] = "1"
            break
        return ".".join(parts)

    def _load_state(self, payload, strict: bool) -> None:
        if isinstance(payload, Mapping):
            for key in ("state_dict", "model_state_dict", "model", "ema"):
                if isinstance(payload.get(key), Mapping):
                    payload = payload[key]
                    break
        if not isinstance(payload, Mapping):
            raise TypeError("MobileOne checkpoint must contain a state-dict mapping.")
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
            raise RuntimeError(f"MobileOne-S2 checkpoint matched only {loaded:.1%} of backbone weights.")
        if strict and len(matched) != len(target):
            raise RuntimeError(f"Strict MobileOne-S2 load left {len(target) - len(matched)} tensors unmatched.")
        self.load_state_dict(matched, strict=False)

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        x = images
        if self.normalize_input:
            x = (x - self.input_mean.to(dtype=x.dtype)) / self.input_std.to(dtype=x.dtype)
        x = self.stage0(x)
        c2 = self.stage1(x)
        c3 = self.stage2(c2)
        c4 = self.stage3(c3)
        c5 = self.stage4(c4)
        return c2, c3, c4, c5

    @torch.no_grad()
    def reparameterize(self) -> "MobileOne":
        """Fold every training branch into its deploy-time convolution."""
        self.eval()
        for module in list(self.modules()):
            if isinstance(module, MobileOneBlock):
                module.reparameterize()
        return self

    def train(self, mode: bool = True) -> "MobileOne":
        super().train(mode)
        if mode and self.norm_eval:
            for layer in self.modules():
                if isinstance(layer, nn.modules.batchnorm._BatchNorm):
                    layer.eval()
        return self


class MobileOneS0(MobileOne):
    """Official MobileOne-S0 preset returning C2-C5."""

    pretrained_url = MOBILEONE_VARIANTS["s0"]["pretrained_url"]

    def __init__(self, **kwargs) -> None:
        kwargs.setdefault("variant", "s0")
        super().__init__(**kwargs)


class MobileOneS1(MobileOne):
    """Official MobileOne-S1 preset returning C2-C5."""

    pretrained_url = MOBILEONE_VARIANTS["s1"]["pretrained_url"]

    def __init__(self, **kwargs) -> None:
        kwargs.setdefault("variant", "s1")
        super().__init__(**kwargs)


class MobileOneS2(MobileOne):
    """Backward-compatible MobileOne-S2 preset returning C2-C5."""

    pretrained_url = MOBILEONE_VARIANTS["s2"]["pretrained_url"]

    def __init__(self, **kwargs) -> None:
        kwargs.setdefault("variant", "s2")
        super().__init__(**kwargs)
