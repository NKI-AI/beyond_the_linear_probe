"""Segmentation heads on top of frozen / adapted ViT feature maps.

Both heads take a list of feature maps ``(B, C, d, h, w)`` (one per tapped block,
all on the same token grid) and return logits at ``out_size`` (the input crop
size). ``stride`` is the voxel size of one token in ``(D, H, W)``: TAP-CT
``(4, 8, 8)``, SPECTRE ``(8, 16, 16)``.

* :class:`LinearSegHead` — the TAP-CT paper protocol: one ``1×1×1`` convolution on
  the last tapped map, trilinearly upsampled to the crop size.
* :class:`MultiTapSegDecoder` — a light UNETR-style decoder: every tap is projected
  to ``base_channels``, concatenated, fused, then upsampled ×2 per stage (per axis
  while that axis still has stride > 1) with ``3×3×3`` conv + InstanceNorm +
  LeakyReLU, halving channels each stage (min 16), and a final ``1×1×1`` conv.
  For hierarchical backbones (Jolia) ``in_channels`` is one value per tap and the taps
  are fused on the grid of tap ``fuse_index`` (whose voxel size is ``stride``).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


def _up(x: torch.Tensor, size: tuple[int, int, int]) -> torch.Tensor:
    if tuple(x.shape[-3:]) == tuple(size):
        return x
    return F.interpolate(x, size=size, mode="trilinear", align_corners=False)


class LinearSegHead(nn.Module):
    def __init__(self, in_channels: int, num_classes: int) -> None:
        super().__init__()
        self.proj = nn.Conv3d(int(in_channels), int(num_classes), kernel_size=1)

    def forward(self, feats: list[torch.Tensor], out_size: tuple[int, int, int]) -> torch.Tensor:
        return _up(self.proj(feats[-1]), tuple(int(s) for s in out_size))


class _ConvBlock(nn.Sequential):
    def __init__(self, cin: int, cout: int) -> None:
        super().__init__(
            nn.Conv3d(cin, cout, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(cout, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )


class MultiTapSegDecoder(nn.Module):
    def __init__(
        self,
        in_channels: int | tuple[int, ...] | list[int],
        num_taps: int,
        num_classes: int,
        stride: tuple[int, int, int],
        base_channels: int = 128,
        fuse_index: int = -1,
    ) -> None:
        super().__init__()
        if num_taps < 1:
            raise ValueError("num_taps must be >= 1")
        self.stride = tuple(int(s) for s in stride)
        if any(s < 1 for s in self.stride):
            raise ValueError(f"stride must be positive, got {stride}")
        self.num_taps = int(num_taps)
        channels = [int(in_channels)] * self.num_taps if isinstance(in_channels, int) else [int(c) for c in in_channels]
        if len(channels) != self.num_taps:
            raise ValueError(f"{len(channels)} in_channels for {self.num_taps} taps")
        self.fuse_index = int(fuse_index)
        self.proj = nn.ModuleList([nn.Conv3d(c, int(base_channels), kernel_size=1) for c in channels])
        self.fuse = _ConvBlock(int(base_channels) * num_taps, int(base_channels))

        # Stage i doubles every axis whose remaining stride is still > 1.
        self.stage_scales: list[tuple[int, int, int]] = []
        remaining = list(self.stride)
        n_stages = max(int(math.ceil(math.log2(s))) if s > 1 else 0 for s in self.stride)
        stages: list[nn.Module] = []
        cin = int(base_channels)
        for _ in range(n_stages):
            scale = tuple(2 if r > 1 else 1 for r in remaining)
            remaining = [max(1, r // 2) if r > 1 else 1 for r in remaining]
            cout = max(16, cin // 2)
            stages.append(_ConvBlock(cin, cout))
            self.stage_scales.append(scale)  # type: ignore[arg-type]
            cin = cout
        self.stages = nn.ModuleList(stages)
        self.out = nn.Conv3d(cin, int(num_classes), kernel_size=1)

    def forward(self, feats: list[torch.Tensor], out_size: tuple[int, int, int]) -> torch.Tensor:
        if len(feats) != self.num_taps:
            raise ValueError(f"expected {self.num_taps} feature maps, got {len(feats)}")
        ref = tuple(feats[self.fuse_index].shape[-3:])
        x = torch.cat([_up(p(f), ref) for p, f in zip(self.proj, feats)], dim=1)
        x = self.fuse(x)
        for scale, block in zip(self.stage_scales, self.stages):
            size = tuple(int(n * s) for n, s in zip(x.shape[-3:], scale))
            x = block(F.interpolate(x, size=size, mode="trilinear", align_corners=False))
        return _up(self.out(x), tuple(int(s) for s in out_size))


__all__ = ["LinearSegHead", "MultiTapSegDecoder"]
