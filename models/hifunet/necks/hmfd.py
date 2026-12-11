"""Hierarchical multi-scale feature fusion decoder (HMFD) for HiFUNet."""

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


class HierarchicalMultiScaleFusionDecoder(nn.Module):
    """Fuse deep semantics into stride-4 features with encoder skip connections."""

    def __init__(
        self,
        in_channels: Sequence[int] = (32, 64, 96, 128),
        fusion_channels: int = 64,
        skip_attention_levels: Sequence[str] = ("P2", "P3"),
        coordinate_attention_levels: Sequence[str] = (),
    ) -> None:
        super().__init__()
        self.in_channels = tuple(in_channels)
        self.fusion_channels = fusion_channels
        self.skip_attention_levels = frozenset(skip_attention_levels)
        self.coordinate_attention_levels = frozenset(coordinate_attention_levels)
        self.lateral = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(channels, fusion_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(fusion_channels),
                nn.ReLU(inplace=True),
            )
            for channels in self.in_channels
        )
        self.deep_refine = nn.Sequential(
            DepthwiseSeparableConvBNReLU(fusion_channels, fusion_channels),
            DepthwiseSeparableConvBNReLU(fusion_channels, fusion_channels),
        )
        self.skip_fusion = nn.ModuleList(
            nn.Sequential(
                DepthwiseSeparableConvBNReLU(2 * fusion_channels, fusion_channels),
                DepthwiseSeparableConvBNReLU(fusion_channels, fusion_channels),
            )
            for _ in range(len(self.in_channels) - 1)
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

    def forward(self, inputs: Sequence[Tensor]) -> tuple[Tensor, ...]:
        if len(inputs) != len(self.in_channels):
            raise ValueError(
                f"Expected {len(self.in_channels)} backbone maps, received {len(inputs)}."
            )
        lateral = [layer(feature) for layer, feature in zip(self.lateral, inputs)]
        outputs: list[Tensor | None] = [None] * len(lateral)
        current = self.deep_refine(lateral[-1])
        outputs[-1] = current
        for index in range(len(lateral) - 2, -1, -1):
            level = f"P{index + 2}"
            upsampled = F.interpolate(
                current,
                size=lateral[index].shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            if level in self.skip_gates:
                lateral[index] = self.skip_gates[level](lateral[index], upsampled)
            current = self.skip_fusion[index](
                torch.cat((lateral[index], upsampled), dim=1)
            )
            if level in self.coordinate_attention:
                current = self.coordinate_attention[level](current)
            outputs[index] = current
        if "P5" in self.coordinate_attention:
            outputs[-1] = self.coordinate_attention["P5"](outputs[-1])
        return tuple(feature for feature in outputs if feature is not None)
