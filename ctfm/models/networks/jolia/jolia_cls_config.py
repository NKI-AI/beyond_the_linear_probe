"""Pydantic config for :class:`~ctfm.models.networks.jolia.JoliaClsModel`."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from ctfm.config.registry import register_config
from ctfm.models.networks.pillar0.pillar0_cls_config import Pillar0ClsConfig


@register_config
class JoliaClsConfig(Pillar0ClsConfig):
    """Jolia vision tower (Pillar-0 Atlas family) + linear / attention probe; same method knobs as Pillar-0."""

    name: Literal["jolia_cls"] = "jolia_cls"  # type: ignore[assignment]
    pretrained_name: str = Field(default="raidium/Jolia", description="HF repo id or local snapshot path.")
    modality: str = Field(default="abdomen_ct", description="Atlas modality key of the Jolia checkpoint.")
    hidden_dim: int = Field(default=576, description="Probe / embedding dim (3 Atlas scales x 192).")
    hu_floor: float | None = Field(default=-1024.0, description="Clamp HU from below (Jolia pads with -1024).")
    swap_hw: bool = Field(
        default=True,
        description="Swap H and W of the loader's (D, H, W) = (Z, Y, X) so that H = X, W = Y as in Jolia's input.",
    )
    backbone_drop_path: float | None = Field(
        default=None,
        description="Stochastic-depth rate of the vision tower while training (LoRA / fine-tuning). None keeps the "
        "checkpoint's own rates (up to 0.3); 0.0 turns it off, as in TAP-CT, SPECTRE and Pillar-0.",
    )
