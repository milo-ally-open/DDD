"""Hierarchical multi-scale feature fusion decoder (HMFD) for HiFUNet."""

import math
from typing import Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class DepthwiseSeparableConvBNReLU(nn.Sequential):
    """Depthwise spatial convolution plus pointwise channel mixing."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=3,
                padding=1,
                groups=in_channels,
                bias=False,
            ),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class SkipAttentionGate(nn.Module):
    """Spatially gate an encoder skip with its coarser decoder context."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.skip_projection = nn.Conv2d(channels, hidden, kernel_size=1, bias=False)
        self.context_projection = nn.Conv2d(channels, hidden, kernel_size=1, bias=False)
        self.activation = nn.ReLU(inplace=True)
        self.score = nn.Conv2d(hidden, 1, kernel_size=1, bias=True)
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)

    def forward(self, skip: Tensor, context: Tensor) -> Tensor:
        gate = torch.sigmoid(
            self.score(self.activation(self.skip_projection(skip) + self.context_projection(context)))
        )
        # Identity at initialization keeps the baseline feature scale stable.
        return skip * (2.0 * gate)


class CoordinateAttention(nn.Module):
    """Small coordinate attention block with separate height/width context."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(8, channels // reduction)
        self.reduce = nn.Conv2d(channels, hidden, kernel_size=1, bias=False)
        self.norm = nn.BatchNorm2d(hidden)
        self.activation = nn.Hardswish(inplace=True)
        self.height_score = nn.Conv2d(hidden, channels, kernel_size=1)
        self.width_score = nn.Conv2d(hidden, channels, kernel_size=1)

    def forward(self, feature: Tensor) -> Tensor:
        height, width = feature.shape[-2:]
        height_context = feature.mean(dim=3, keepdim=True)
        width_context = feature.mean(dim=2, keepdim=True).transpose(2, 3)
        context = torch.cat((height_context, width_context), dim=2)
        context = self.activation(self.norm(self.reduce(context)))
        height_context, width_context = torch.split(context, (height, width), dim=2)
        width_context = width_context.transpose(2, 3)
        height_weight = torch.sigmoid(self.height_score(height_context))
        width_weight = torch.sigmoid(self.width_score(width_context))
        return feature * height_weight * width_weight


class ECABlock(nn.Module):
    """Efficient Channel Attention (CVPR 2020) via adaptive 1D channel conv."""

    def __init__(self, channels: int, gamma: int = 2, b: int = 1) -> None:
        super().__init__()
        t = int(abs((math.log2(max(channels, 2)) + b) / gamma))
        k = t if t % 2 == 1 else t + 1
        k = max(k, 3)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)

    def forward(self, feature: Tensor) -> Tensor:
        y = feature.mean(dim=(-2, -1), keepdim=False).unsqueeze(1)
        y = torch.sigmoid(self.conv(y)).squeeze(1).unsqueeze(-1).unsqueeze(-1)
        return feature * y


class SimAM(nn.Module):
    """Parameter-free 3D neuron energy attention (ICML 2021)."""

    def __init__(self, e_lambda: float = 1e-4) -> None:
        super().__init__()
        self.e_lambda = float(e_lambda)

    def forward(self, feature: Tensor) -> Tensor:
        _, _, height, width = feature.shape
        n = max(height * width - 1, 1)
        diff_sq = (feature - feature.mean(dim=(-2, -1), keepdim=True)).pow(2)
        var = diff_sq.sum(dim=(-2, -1), keepdim=True) / n
        energy_inv = diff_sq / (4.0 * (var + self.e_lambda)) + 0.5
        return feature * torch.sigmoid(energy_inv)


class DySample(nn.Module):
    """Point-sampling dynamic upsampler (ICCV 2023) without custom CUDA kernels."""

    def __init__(
        self,
        in_channels: int,
        scale: int = 2,
        style: str = "lp",
        groups: int = 4,
        dyscope: bool = True,
    ) -> None:
        super().__init__()
        if style not in ("lp", "pl"):
            raise ValueError("DySample style must be 'lp' or 'pl'.")
        if in_channels % groups != 0:
            raise ValueError(f"DySample in_channels ({in_channels}) must be divisible by groups ({groups}).")
        if style == "pl" and in_channels % (scale ** 2) != 0:
            raise ValueError(f"DySample 'pl' style requires in_channels % scale**2 == 0.")
        self.scale = int(scale)
        self.style = style
        self.groups = int(groups)
        proj_in = in_channels // (scale ** 2) if style == "pl" else in_channels
        out_channels = 2 * groups if style == "pl" else 2 * groups * (scale ** 2)
        self.offset = nn.Conv2d(proj_in, out_channels, kernel_size=1)
        nn.init.normal_(self.offset.weight, mean=0.0, std=0.001)
        nn.init.zeros_(self.offset.bias)
        self.scope = (
            nn.Conv2d(proj_in, out_channels, kernel_size=1, bias=False)
            if dyscope
            else None
        )
        if self.scope is not None:
            nn.init.zeros_(self.scope.weight)
        self.register_buffer("init_pos", self._build_init_pos())

    def _build_init_pos(self) -> Tensor:
        half = (self.scale - 1) / 2.0
        coords = torch.arange(-half, half + 1.0) / self.scale
        grid_y, grid_x = torch.meshgrid(coords, coords, indexing="ij")
        grid = torch.stack((grid_x, grid_y), dim=0)
        return grid.repeat(1, self.groups, 1).reshape(1, -1, 1, 1)

    def _sample(self, feature: Tensor, offset: Tensor) -> Tensor:
        batch, _, height, width = offset.shape
        # Use .reshape() instead of .view() so CUDA channels_last tensors remain safe without extra copies.
        offset = offset.reshape(batch, 2, -1, height, width)
        coords_h = torch.arange(height, device=feature.device, dtype=feature.dtype) + 0.5
        coords_w = torch.arange(width, device=feature.device, dtype=feature.dtype) + 0.5
        grid_y, grid_x = torch.meshgrid(coords_h, coords_w, indexing="ij")
        coords = torch.stack((grid_x, grid_y), dim=0).unsqueeze(1).unsqueeze(0)
        normalizer = torch.tensor([width, height], dtype=feature.dtype, device=feature.device).view(1, 2, 1, 1, 1)
        norm_coords = 2.0 * (coords + offset) / normalizer - 1.0
        norm_coords = (
            F.pixel_shuffle(norm_coords.reshape(batch, -1, height, width), self.scale)
            .reshape(batch, 2, -1, self.scale * height, self.scale * width)
            .permute(0, 2, 3, 4, 1)
            .contiguous()
            .flatten(0, 1)
        )
        grouped = feature.reshape(batch * self.groups, -1, height, width).contiguous()
        sampled = F.grid_sample(
            grouped,
            norm_coords,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )
        return sampled.reshape(batch, -1, self.scale * height, self.scale * width)

    def forward(self, feature: Tensor, target_size: tuple[int, int] | None = None) -> Tensor:
        init_pos = self.init_pos.to(dtype=feature.dtype, device=feature.device)
        if self.style == "pl":
            shuffled = F.pixel_shuffle(feature, self.scale)
            raw_offset = self.offset(shuffled)
            if self.scope is not None:
                raw_offset = raw_offset * torch.sigmoid(self.scope(shuffled))
                offset = F.pixel_unshuffle(raw_offset, self.scale) * 0.5 + init_pos
            else:
                offset = F.pixel_unshuffle(raw_offset, self.scale) * 0.25 + init_pos
        else:
            raw_offset = self.offset(feature)
            if self.scope is not None:
                offset = raw_offset * torch.sigmoid(self.scope(feature)) * 0.5 + init_pos
            else:
                offset = raw_offset * 0.25 + init_pos
        out = self._sample(feature, offset)
        if target_size is not None and out.shape[-2:] != tuple(target_size):
            out = F.interpolate(out, size=target_size, mode="bilinear", align_corners=False)
        return out


class FastNormalizedFusion(nn.Module):
    """BiFPN-style fast normalized weighted sum (CVPR 2020) followed by DSConv."""

    def __init__(self, channels: int, num_inputs: int = 2, eps: float = 1e-4) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weights = nn.Parameter(torch.ones(num_inputs, dtype=torch.float32))
        self.refine = nn.Sequential(
            DepthwiseSeparableConvBNReLU(channels, channels),
            DepthwiseSeparableConvBNReLU(channels, channels),
        )

    def forward(self, *inputs: Tensor) -> Tensor:
        positive = F.relu(self.weights)
        normed = positive / (positive.sum() + self.eps)
        fused = sum(w * x for w, x in zip(normed, inputs))
        return self.refine(fused)


class HierarchicalMultiScaleFusionDecoder(nn.Module):
    """Fuse deep semantics into stride-4 features with configurable attention & upsampling."""

    def __init__(
        self,
        in_channels: Sequence[int] = (32, 64, 96, 128),
        fusion_channels: int = 64,
        skip_attention_levels: Sequence[str] = ("P2", "P3"),
        coordinate_attention_levels: Sequence[str] = (),
        eca_levels: Sequence[str] = (),
        simam_levels: Sequence[str] = (),
        upsample_type: str = "bilinear",
        upsample_levels: Sequence[str] | None = None,
        dysample_groups: int = 4,
        dysample_style: str = "lp",
        dysample_dyscope: bool = True,
        fusion_mode: str = "concat",
        bidirectional_fusion: bool = False,
        use_skip_connections: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = tuple(in_channels)
        self.fusion_channels = fusion_channels
        self.use_skip_connections = bool(use_skip_connections)
        self.skip_attention_levels = frozenset(skip_attention_levels) if self.use_skip_connections else frozenset()
        self.coordinate_attention_levels = frozenset(coordinate_attention_levels)
        self.eca_levels = frozenset(eca_levels)
        self.simam_levels = frozenset(simam_levels)
        self.upsample_type = str(upsample_type).strip().casefold()
        if self.upsample_type not in ("bilinear", "dysample"):
            raise ValueError("upsample_type must be 'bilinear' or 'dysample'.")
        self.fusion_mode = str(fusion_mode).strip().casefold()
        if self.fusion_mode not in ("concat", "weighted"):
            raise ValueError("fusion_mode must be 'concat' or 'weighted'.")
        self.bidirectional_fusion = bool(bidirectional_fusion)
        if self.bidirectional_fusion and not self.use_skip_connections:
            raise ValueError("bidirectional_fusion currently requires use_skip_connections=True.")
        default_upsample_levels = tuple(f"P{index + 2}" for index in range(len(self.in_channels) - 1))
        self.upsample_levels = frozenset(
            default_upsample_levels if upsample_levels is None else upsample_levels
        )

        self.lateral = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(channels, fusion_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(fusion_channels),
                nn.ReLU(inplace=True),
            )
            if (self.use_skip_connections or index == len(self.in_channels) - 1)
            else nn.Identity()
            for index, channels in enumerate(self.in_channels)
        )
        self.deep_refine = nn.Sequential(
            DepthwiseSeparableConvBNReLU(fusion_channels, fusion_channels),
            DepthwiseSeparableConvBNReLU(fusion_channels, fusion_channels),
        )
        if not self.use_skip_connections:
            self.skip_fusion = nn.ModuleList(
                nn.Sequential(
                    DepthwiseSeparableConvBNReLU(fusion_channels, fusion_channels),
                    DepthwiseSeparableConvBNReLU(fusion_channels, fusion_channels),
                )
                for _ in range(len(self.in_channels) - 1)
            )
        elif self.fusion_mode == "weighted":
            self.skip_fusion = nn.ModuleList(
                FastNormalizedFusion(fusion_channels, num_inputs=2)
                for _ in range(len(self.in_channels) - 1)
            )
        else:
            self.skip_fusion = nn.ModuleList(
                nn.Sequential(
                    DepthwiseSeparableConvBNReLU(2 * fusion_channels, fusion_channels),
                    DepthwiseSeparableConvBNReLU(fusion_channels, fusion_channels),
                )
                for _ in range(len(self.in_channels) - 1)
            )
        self.upsamplers = nn.ModuleDict(
            {
                f"P{index + 2}": DySample(
                    fusion_channels,
                    scale=2,
                    style=dysample_style,
                    groups=dysample_groups,
                    dyscope=dysample_dyscope,
                )
                for index in range(len(self.in_channels) - 1)
                if self.upsample_type == "dysample" and f"P{index + 2}" in self.upsample_levels
            }
        )
        self.skip_gates = nn.ModuleDict(
            {
                f"P{index + 2}": SkipAttentionGate(fusion_channels)
                for index in range(len(self.in_channels) - 1)
                if f"P{index + 2}" in self.skip_attention_levels
            }
        )
        self.coordinate_attention = nn.ModuleDict(
            {
                f"P{index + 2}": CoordinateAttention(fusion_channels)
                for index in range(len(self.in_channels))
                if f"P{index + 2}" in self.coordinate_attention_levels
            }
        )
        self.eca_attention = nn.ModuleDict(
            {
                f"P{index + 2}": ECABlock(fusion_channels)
                for index in range(len(self.in_channels))
                if f"P{index + 2}" in self.eca_levels
            }
        )
        self.simam_attention = nn.ModuleDict(
            {
                f"P{index + 2}": SimAM()
                for index in range(len(self.in_channels))
                if f"P{index + 2}" in self.simam_levels
            }
        )
        if self.bidirectional_fusion:
            self.bottom_up_downsamples = nn.ModuleList(
                nn.Sequential(
                    nn.Conv2d(
                        fusion_channels,
                        fusion_channels,
                        kernel_size=3,
                        stride=2,
                        padding=1,
                        groups=fusion_channels,
                        bias=False,
                    ),
                    nn.BatchNorm2d(fusion_channels),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(fusion_channels, fusion_channels, kernel_size=1, bias=False),
                    nn.BatchNorm2d(fusion_channels),
                    nn.ReLU(inplace=True),
                )
                for _ in range(len(self.in_channels) - 1)
            )
            self.bottom_up_fusion = nn.ModuleList(
                FastNormalizedFusion(fusion_channels, num_inputs=3 if index < len(self.in_channels) - 2 else 2)
                for index in range(len(self.in_channels) - 1)
            )

    def _apply_post_attention(self, level: str, feature: Tensor) -> Tensor:
        if level in self.coordinate_attention:
            feature = self.coordinate_attention[level](feature)
        if level in self.eca_attention:
            feature = self.eca_attention[level](feature)
        if level in self.simam_attention:
            feature = self.simam_attention[level](feature)
        return feature

    def forward(self, inputs: Sequence[Tensor]) -> tuple[Tensor, ...]:
        if len(inputs) != len(self.in_channels):
            raise ValueError(
                f"Expected {len(self.in_channels)} backbone maps, received {len(inputs)}."
            )
        outputs: list[Tensor | None] = [None] * len(inputs)
        lateral_features: list[Tensor | None] = [None] * len(inputs)
        top_lateral = self.lateral[-1](inputs[-1])
        lateral_features[-1] = top_lateral
        current = self.deep_refine(top_lateral)
        outputs[-1] = current
        for index in range(len(inputs) - 2, -1, -1):
            level = f"P{index + 2}"
            target_size = inputs[index].shape[-2:]
            if level in self.upsamplers:
                upsampled = self.upsamplers[level](current, target_size=target_size)
            else:
                upsampled = F.interpolate(
                    current,
                    size=target_size,
                    mode="bilinear",
                    align_corners=False,
                )
            if not self.use_skip_connections:
                current = self.skip_fusion[index](upsampled)
            else:
                skip_feat = self.lateral[index](inputs[index])
                if self.bidirectional_fusion:
                    lateral_features[index] = skip_feat
                if level in self.skip_gates:
                    skip_feat = self.skip_gates[level](skip_feat, upsampled)
                if self.fusion_mode == "weighted":
                    current = self.skip_fusion[index](skip_feat, upsampled)
                else:
                    current = self.skip_fusion[index](torch.cat((skip_feat, upsampled), dim=1))
            if not self.bidirectional_fusion:
                current = self._apply_post_attention(level, current)
            outputs[index] = current

        if self.bidirectional_fusion:
            td_outputs = [feature for feature in outputs if feature is not None]
            bu_outputs: list[Tensor] = [self._apply_post_attention("P2", td_outputs[0])]
            for bu_idx in range(len(self.in_channels) - 1):
                target_idx = bu_idx + 1
                level = f"P{target_idx + 2}"
                down = self.bottom_up_downsamples[bu_idx](bu_outputs[-1])
                if down.shape[-2:] != td_outputs[target_idx].shape[-2:]:
                    down = F.interpolate(
                        down, size=td_outputs[target_idx].shape[-2:], mode="bilinear", align_corners=False
                    )
                if target_idx < len(self.in_channels) - 1:
                    lateral_feature = lateral_features[target_idx]
                    if lateral_feature is None:
                        raise RuntimeError(
                            f"Missing lateral feature for bidirectional fusion at P{target_idx + 2}."
                        )
                    fused = self.bottom_up_fusion[bu_idx](
                        lateral_feature, td_outputs[target_idx], down
                    )
                else:
                    fused = self.bottom_up_fusion[bu_idx](td_outputs[target_idx], down)
                bu_outputs.append(self._apply_post_attention(level, fused))
            return tuple(bu_outputs)

        outputs[-1] = self._apply_post_attention(f"P{len(self.in_channels) + 1}", outputs[-1])
        return tuple(feature for feature in outputs if feature is not None)
