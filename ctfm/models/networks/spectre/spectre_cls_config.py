"""Pydantic config for :class:`~ctfm.models.networks.spectre.SpectreClsModel`."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from ctfm.config.base import BaseConfig
from ctfm.config.registry import register_config


@register_config
class SpectreClsConfig(BaseConfig):
    """SPECTRE-Large (ViT-L crops + feature combiner) with linear / attention / ABMIL probes.

    Expects volumes windowed to ``[0, 1]`` with the SPECTRE HU window ``[-1000, 1000]``,
    reoriented to RAS and resampled to SPECTRE's evaluation spacing (0.5, 0.5, 1.0) mm,
    padded / centre-cropped to a multiple of the ``128×128×64`` crop (the CVPR26 baseline
    uses 512×512×256 → a 4×4×4 crop grid). The model tiles the volume exactly like
    ``spectre.windowing.window_scan`` and attends over the crop grid with the pretrained
    feature combiner; probes read the combiner's CLS / crop tokens.
    """

    name: Literal["spectre_cls"] = "spectre_cls"

    pretrained_name: str = Field(default="cclaess/SPECTRE-Large", description="Hugging Face model id or local path.")
    num_tasks: int = Field(default=1, description="Number of binary output heads.")
    training_mode: Literal["frozen_backbone", "lora", "dora", "attention_finetune", "mlp_finetune", "full_finetune"] = Field(default="frozen_backbone")
    feature_mode: Literal["combiner", "backbone_cls"] = Field(
        default="combiner",
        description=(
            "``combiner``: pretrained feature combiner over the crop grid → CLS + one token per crop "
            "(SPECTRE pipeline). ``backbone_cls``: per-crop backbone CLS tokens only (no combiner)."
        ),
    )
    crop_size: tuple[int, int, int] = Field(default=(128, 128, 64), description="Backbone crop (H, W, D) = (X, Y, Z).")
    input_axes: Literal["zyx", "xyz"] = Field(
        default="xyz",
        description="``xyz`` permutes the (D, H, W) training tensor to SPECTRE's (X, Y, Z); pair with orientation RAS.",
    )
    max_crops_per_forward: int = Field(default=16, ge=1, description="Crops per backbone call (memory bound).")
    max_train_crops: int | None = Field(
        default=None,
        description="Training only: random contiguous sub-grid with at most this many crops (eval uses the full grid).",
    )
    head_type: Literal["linear", "attention"] = Field(default="linear")
    head_dropout: float = Field(default=0.2)
    probe_num_layers: int = Field(default=2)
    probe_num_heads: int = Field(default=8)
    probe_mlp_ratio: float = Field(default=4.0)
    lora_r: int = Field(default=16)
    lora_alpha: float = Field(default=32.0)
    lora_dropout: float = Field(default=0.1)
    lora_target_names: tuple[str, ...] = Field(
        default=("q", "kv"),
        description="Linear layer names to adapt (SPECTRE attention has separate ``q`` and fused ``kv``).",
    )
    lora_include_pattern: str | None = Field(
        default=None,
        description=(
            "Regex on module paths relative to the extractor (``backbone.blocks.<i>...``, "
            "``feature_combiner.blocks.<i>...``); None adapts every matching layer."
        ),
    )
    lora_rank_stabilized: bool = Field(
        default=False,
        description="rsLoRA: scale the low-rank update by alpha / sqrt(r) instead of alpha / r.",
    )
    trust_remote_code: bool = Field(default=True)
    probe_init_checkpoint: str | None = Field(default=None)
    probe_init_max_iteration: int | None = Field(default=None)
    backbone_lr: float | None = Field(default=None)
    head_lr: float | None = Field(default=None)
    backbone_weight_decay: float | None = Field(default=None)
    backbone_layer_decay: float | None = Field(
        default=None, description="Layer-wise LR decay of the backbone (full / partial fine-tuning); None = one backbone LR."
    )
    head_weight_decay: float | None = Field(default=None)
    multi_crop_abmil: bool = Field(default=False, description="Gated ABMIL over the crop tokens.")
    multi_crop_pool: Literal["abmil", "mean", "sum", "max"] = Field(default="abmil")
    bag_attn_hidden: int = Field(default=128)
