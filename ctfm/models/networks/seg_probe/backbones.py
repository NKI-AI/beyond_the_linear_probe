"""Dense-feature adapters over the CT foundation models used by the segmentation probes.

Every adapter exposes the same small surface to :class:`SegProbeModel`:

* ``embed_dim`` / ``stride`` — channels of a token and its voxel footprint ``(D, H, W)``.
* ``module`` — the pretrained ``nn.Module`` that LoRA / DoRA / full fine-tuning act on
  (and that is kept in ``eval`` mode when frozen).
* ``input_pad_value`` — what to pad *input* volumes with (sliding-window borders).
* ``features(x)`` — ``(B, 1, D, H, W)`` input in the dataset's intensity space →
  list of ``(B, embed_dim, d, h, w)`` maps, one per tapped block, in ``(D, H, W)``
  order on the same token grid.
* ``lora_target_names`` / ``late_pattern`` — the attention projections LoRA adapts
  and the regex selecting the late blocks for the ``lorag`` method (same patterns
  as the classification suite).

TAP-CT takes HU (clipped to ``[-1008, 822]`` and z-scored here, as in
:class:`~ctfm.models.networks.tapct.TapCTClsModel`); windows are ``(12, 224, 224)``
with patch ``(4, 8, 8)``. SPECTRE takes ``[0, 1]``-windowed intensities (the YAML's
``ScaleIntensityRange(-1000, 1000)``) and ``(128, 128, 64)`` crops in its own
``(X, Y, Z)`` order with patch ``(16, 16, 8)``; the adapter permutes ``(D, H, W)``
→ ``(X, Y, Z)`` and back (pair with orientation ``RAS``), so its stride in
``(D, H, W)`` is ``(8, 16, 16)``. Jolia takes HU at 1.5 mm in windows of 192^3 and returns its three
Atlas scales (strides 6, 24 and 96).
"""

from __future__ import annotations

import logging

import torch
import torch.nn.functional as F
from torch import nn

from ctfm.models.networks.tapct.tapct_cls import TAPCT_HU_MEAN, TAPCT_HU_STD, patch_tapct_attention_to_sdpa

logger = logging.getLogger(__name__)

TAPCT_HU_MIN = -1008.0
TAPCT_HU_MAX = 822.0
TAPCT_DEFAULT_TAPS = (2, 5, 8, 11)  # 0-based blocks of the 12-block ViT-B
SPECTRE_DEFAULT_TAPS = (5, 11, 17, 23)  # 0-based blocks of the 24-block ViT-L


class DenseBackbone(nn.Module):
    """Base class; subclasses set the attributes documented in the module docstring."""

    embed_dim: int
    stride: tuple[int, int, int]
    input_pad_value: float
    lora_target_names: tuple[str, ...]
    late_pattern: str | None
    taps: tuple[int, ...]
    # Hierarchical backbones: channels of every tap and the tap whose grid the decoder fuses on (``stride`` is the
    # stride of that grid). Plain ViTs leave the defaults: every tap has ``embed_dim`` channels on one grid.
    fuse_index: int = -1

    @property
    def tap_channels(self) -> tuple[int, ...]:
        return (self.embed_dim,) * len(self.taps)

    @property
    def module(self) -> nn.Module:
        raise NotImplementedError

    def features(self, x: torch.Tensor) -> list[torch.Tensor]:
        raise NotImplementedError


class TapCTDenseBackbone(DenseBackbone):
    lora_target_names = ("qkv",)
    late_pattern = r"blocks\.(8|9|10|11)\."
    input_pad_value = TAPCT_HU_MIN

    def __init__(
        self,
        pretrained_name: str = "fomofo/tap-ct-b-3d",
        taps: tuple[int, ...] | list[int] = TAPCT_DEFAULT_TAPS,
        trust_remote_code: bool = True,
    ) -> None:
        super().__init__()
        from transformers import AutoModel

        logger.info("Loading TAP-CT backbone from '%s' ...", pretrained_name)
        self.hf = AutoModel.from_pretrained(pretrained_name, trust_remote_code=trust_remote_code)
        self.vit = getattr(self.hf, "model", self.hf)
        if patch_tapct_attention_to_sdpa(self.hf) == 0:
            raise RuntimeError("TAP-CT backbone has no recognisable attention blocks to patch.")
        self.embed_dim = int(self.vit.embed_dim)
        ps = tuple(int(p) for p in self.vit.patch_size)
        if len(ps) != 3:
            raise RuntimeError(f"TAP-CT patch_size must be 3-D, got {ps}")
        self.stride = ps  # (D, H, W) = (4, 8, 8)
        n_blocks = int(self.vit.n_blocks)
        self.taps = tuple(int(t) for t in taps)
        if any(t < 0 or t >= n_blocks for t in self.taps):
            raise ValueError(f"taps {self.taps} out of range for {n_blocks} blocks")

    @property
    def module(self) -> nn.Module:
        return self.hf

    def features(self, x: torch.Tensor) -> list[torch.Tensor]:
        if x.ndim != 5 or x.shape[1] != 1:
            raise ValueError(f"expected (B, 1, D, H, W), got {tuple(x.shape)}")
        x = (x.clamp(TAPCT_HU_MIN, TAPCT_HU_MAX) - TAPCT_HU_MEAN) / TAPCT_HU_STD
        sd = self.stride[0]
        d = x.shape[2]
        if d % sd:
            fill = (TAPCT_HU_MIN - TAPCT_HU_MEAN) / TAPCT_HU_STD
            x = F.pad(x, (0, 0, 0, 0, 0, sd - d % sd), mode="constant", value=fill)
        outs = self.vit.get_intermediate_layers(x, n=list(self.taps), reshape=True, norm=True)
        return [o[:, :, : d // sd + (1 if d % sd else 0)] if d % sd else o for o in outs]


class SpectreDenseBackbone(DenseBackbone):
    lora_target_names = ("q", "kv")
    late_pattern = r"backbone\.blocks\.(1[6-9]|2[0-3])\."
    input_pad_value = 0.0

    def __init__(
        self,
        pretrained_name: str = "cclaess/SPECTRE-Large",
        taps: tuple[int, ...] | list[int] = SPECTRE_DEFAULT_TAPS,
        trust_remote_code: bool = True,
    ) -> None:
        super().__init__()
        from transformers import AutoModel

        logger.info("Loading SPECTRE from '%s' ...", pretrained_name)
        self.hf = AutoModel.from_pretrained(pretrained_name, trust_remote_code=trust_remote_code)
        self.extractor = getattr(self.hf, "model", self.hf)
        self.vit = self.extractor.backbone
        self.embed_dim = int(self.vit.embed_dim)
        ps = tuple(int(p) for p in self.vit.patch_embed.patch_size)  # (X, Y, Z) = (16, 16, 8)
        self.stride = (ps[2], ps[1], ps[0])  # (D, H, W)
        self.crop_size_xyz = tuple(int(c) for c in self.extractor.crop_size)  # (128, 128, 64)
        n_blocks = len(self.vit.blocks)
        self.taps = tuple(int(t) for t in taps)
        if any(t < 0 or t >= n_blocks for t in self.taps):
            raise ValueError(f"taps {self.taps} out of range for {n_blocks} blocks")

    @property
    def module(self) -> nn.Module:
        return self.extractor

    @property
    def roi_size_dhw(self) -> tuple[int, int, int]:
        cx, cy, cz = self.crop_size_xyz
        return (cz, cy, cx)

    def features(self, x: torch.Tensor) -> list[torch.Tensor]:
        if x.ndim != 5 or x.shape[1] != 1:
            raise ValueError(f"expected (B, 1, D, H, W), got {tuple(x.shape)}")
        if tuple(x.shape[2:]) != self.roi_size_dhw:
            raise ValueError(f"SPECTRE windows must be {self.roi_size_dhw} (D, H, W), got {tuple(x.shape[2:])}")
        xyz = x.permute(0, 1, 4, 3, 2).contiguous()  # (B, 1, X, Y, Z)
        outs = self.vit.forward_intermediates(
            xyz, indices=list(self.taps), norm=True, output_fmt="NCHWD", intermediates_only=True
        )
        return [o.permute(0, 1, 4, 3, 2).contiguous() for o in outs]  # (B, C, Z', Y', X') = (D', H', W')


JOLIA_DEFAULT_TAPS = (0, 1, 2)  # the three Atlas scales (strides 6, 24, 96 at 192³)


class JoliaDenseBackbone(DenseBackbone):
    """Jolia v1 (MultiModalAtlas, ``abdomen_ct``): the three Atlas scales as taps.

    Input is HU at 1.5 mm in ``RAI`` order (as the classification suite), clamped at -1024,
    H/W swapped to the authors' ``(S, A, R)``-like layout, and expanded to the 11 CT windows.
    Scale ``s`` is a ``(B, 192, 32 / 4**s, ...)`` grid at stride ``6 * 4**s``; windowed scales
    come back from ``(b d h w) (m0 m1 m2) c`` tokens, the flat last scale from ``b (d h w) c``.
    Hierarchical: ``fuse_index = 0`` (the decoder fuses on the finest grid) and the linear head reads the
    deepest tap.
    """

    lora_target_names = ("q", "kv")
    late_pattern = r"atlas_models\.2\."
    input_pad_value = -1024.0
    fuse_index = 0
    modality = "abdomen_ct"

    def __init__(self, pretrained_name: str, taps: tuple[int, ...] | list[int] = JOLIA_DEFAULT_TAPS, trust_remote_code: bool = True) -> None:
        super().__init__()
        from transformers import AutoModel

        full = AutoModel.from_pretrained(pretrained_name, trust_remote_code=trust_remote_code)
        self.vision = full.vision_model
        del full
        self.taps = tuple(sorted(int(t) for t in taps))
        if any(t < 0 or t > 2 for t in self.taps):
            raise ValueError(f"taps {self.taps} out of range for the 3 Atlas scales")
        cfg = self.vision.model_config["modalities"][self.modality]
        self._patch = tuple(int(p) for p in cfg["patch_size"])
        self._merge = tuple(int(m) for m in cfg["merge_ratio"])
        self._dims = (192, 192, 192)
        self.embed_dim = self._dims[self.taps[-1]]
        p = self._patch[0] * self._merge[0] ** self.taps[self.fuse_index]
        self.stride = (p, p, p)

    @property
    def tap_channels(self) -> tuple[int, ...]:
        return tuple(self._dims[t] for t in self.taps)

    @property
    def module(self) -> nn.Module:
        return self.vision

    def features(self, x: torch.Tensor) -> list[torch.Tensor]:
        from einops import rearrange

        from ctfm.models.networks.pillar0.pillar0_cls import _ct_window_all

        if x.ndim != 5 or x.shape[1] != 1:
            raise ValueError(f"expected (B, 1, D, H, W), got {tuple(x.shape)}")
        if tuple(int(n) for n in x.shape[2:]) != (192, 192, 192):
            raise ValueError(f"Jolia windows must be 192³, got {tuple(x.shape[2:])}")
        bsz = x.shape[0]
        img = _ct_window_all(x.clamp_min(-1024.0).transpose(-1, -2).contiguous())
        v = self.vision
        tokens, _ = v.build_scales({self.modality: img}, batch=None)
        layout = v._multiscale_layout_cache[self.modality]
        grids = v._grid_sizes_cache[self.modality]
        merge, l2g = list(self._merge), v.model_config["modalities"][self.modality]["local2global"]
        scales: list[torch.Tensor] = []
        for level, stage in enumerate(v.atlas_models):
            is_last = len(tokens) == 1 or level == len(v.atlas_models) - 1
            tokens = stage(tokens, grid_sizes=grids[level:], multiscale_layout=layout[level:], merge_ratio=merge,
                           local2global=l2g, modality=self.modality)
            if not is_last:
                scales.append(tokens[0])
                tokens = tokens[1:]
        scales.append(tokens[0])
        out = []
        for t in self.taps:
            s = scales[t]
            side = 192 // (self._patch[0] * self._merge[0] ** t)
            if s.shape[0] == bsz and s.shape[1] == side**3:  # flat scale
                g = rearrange(s, "b (d h w) c -> b c d h w", d=side, h=side, w=side)
            else:
                m0, m1, m2 = self._merge
                g = rearrange(s, "(b d h w) (m0 m1 m2) c -> b c (d m0) (h m1) (w m2)", b=bsz,
                              d=side // m0, h=side // m1, w=side // m2, m0=m0, m1=m1, m2=m2)
            out.append(g.transpose(-1, -2).float().contiguous())
        return out


def build_dense_backbone(name: str, pretrained_name: str | None, taps: list[int] | None, trust_remote_code: bool) -> DenseBackbone:
    if name == "tapct":
        return TapCTDenseBackbone(
            pretrained_name or "fomofo/tap-ct-b-3d", taps or TAPCT_DEFAULT_TAPS, trust_remote_code
        )
    if name == "spectre":
        return SpectreDenseBackbone(
            pretrained_name or "cclaess/SPECTRE-Large", taps or SPECTRE_DEFAULT_TAPS, trust_remote_code
        )
    if name == "jolia":
        return JoliaDenseBackbone(pretrained_name or "raidium/Jolia", taps or JOLIA_DEFAULT_TAPS, trust_remote_code)
    raise ValueError(f"unknown backbone {name!r} (tapct | spectre | jolia)")


__all__ = [
    "DenseBackbone",
    "JoliaDenseBackbone",
    "SpectreDenseBackbone",
    "TapCTDenseBackbone",
    "build_dense_backbone",
    "JOLIA_DEFAULT_TAPS",
    "SPECTRE_DEFAULT_TAPS",
    "TAPCT_DEFAULT_TAPS",
]
