"""Jolia (Raidium, ``raidium/Jolia``) backbone + the same probes as Pillar-0 / TAP-CT / SPECTRE.

Jolia's vision tower is a ``MultiModalAtlas`` (the Pillar-0 Atlas family: multi-scale windowed 3D ViT,
dim 192, stages [2, 2, 8], 6^3 patches, 11 CT-window input channels, one modality ``abdomen_ct``), so the
Pillar-0 wrapper is reused; only loading, input preparation and the pooled readout differ.

Input pipeline (the authors' CVPR26 submission, ``raidium/extract_feat_LP.py``): nibabel closest-to-RAS array
``(H, W, D) = (R, A, S)`` axes, permuted to ``(D, H, W)`` with the depth flipped (superior first), resampled to
1.5 mm isotropic, centre crop / pad (HU -1024) to 192^3, then the 10 anatomical CT windows + minmax.
The data loader delivers ``(D, H, W) = (Z, Y, X)`` reoriented to ``RAI`` (Z superior -> inferior, Y -> anterior,
X -> right) at 1.5 mm and 192^3; this wrapper swaps H and W (so H = X, W = Y as in Jolia), floors HU at -1024
(Jolia's pad value; the loader pads with the scan minimum) and applies the 11 windows.

The organ-query and text heads of the HF model are not loaded into the backbone (only ``vision_model``).
"""

from __future__ import annotations

import logging

import torch
import torch.nn as nn

from ctfm.models.networks.pillar0.pillar0_cls import Pillar0ClsModel

logger = logging.getLogger(__name__)


class JoliaClsModel(Pillar0ClsModel):
    """Classify CT volumes with the Jolia vision tower + linear / attentive probe."""

    def __init__(
        self,
        pretrained_name: str = "raidium/Jolia",
        modality: str = "abdomen_ct",
        hidden_dim: int = 576,
        hu_floor: float | None = -1024.0,
        swap_hw: bool = True,
        backbone_drop_path: float | None = None,
        **kwargs,
    ) -> None:
        self._backbone_drop_path = None if backbone_drop_path is None else float(backbone_drop_path)
        self._hu_floor = None if hu_floor is None else float(hu_floor)
        self._swap_hw = bool(swap_hw)
        super().__init__(pretrained_name=pretrained_name, modality=modality, hidden_dim=hidden_dim, **kwargs)

    def _load_backbone(self, auto_model: type, pretrained_name: str, trust_remote_code: bool) -> nn.Module:
        full = auto_model.from_pretrained(pretrained_name, trust_remote_code=trust_remote_code)
        vision = full.vision_model
        if self._backbone_drop_path is not None:
            # The checkpoint config carries its pretraining stochastic depth (up to 0.3), which is active whenever the
            # tower is in train mode (LoRA / fine-tuning). The other backbones train without it.
            n = 0
            for mod in vision.modules():
                if type(mod).__name__ == "DropPath" and hasattr(mod, "drop_prob"):
                    mod.drop_prob = self._backbone_drop_path
                    n += 1
            logger.info("Jolia: stochastic depth of %d DropPath modules set to %.3f.", n, self._backbone_drop_path)
        logger.info(
            "Jolia: kept vision_model (%d params); dropped organ-query / text heads (%d params).",
            sum(p.numel() for p in vision.parameters()),
            sum(p.numel() for p in full.parameters()) - sum(p.numel() for p in vision.parameters()),
        )
        return vision

    def _prep_input(self, data: torch.Tensor) -> torch.Tensor:
        if data.ndim != 5:
            raise ValueError(f"Expected (B,C,D,H,W), got {tuple(data.shape)}")
        out = data
        if self._hu_floor is not None:
            out = out.clamp_min(self._hu_floor)
        if self._swap_hw:
            out = out.transpose(-1, -2)
        return super()._prep_input(out.contiguous())

    def _extract_pooled(self, data: torch.Tensor) -> torch.Tensor:
        """``(B, 576)`` global embedding: max-pool of each Atlas scale, concatenated (Jolia ``pooler_output``)."""

        def _call() -> torch.Tensor:
            return self.backbone({self.modality: data}).float()

        if self.training_mode == "frozen_backbone":
            with torch.no_grad():
                return _call()
        return _call()


# Registry alias: JoliaClsConfig -> JoliaCls
JoliaCls = JoliaClsModel

__all__ = ["JoliaCls", "JoliaClsModel"]
