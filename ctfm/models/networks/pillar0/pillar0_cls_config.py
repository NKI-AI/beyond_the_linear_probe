"""Pydantic config for :class:`~ctfm.models.networks.pillar0.Pillar0ClsModel`."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from ctfm.config.base import BaseConfig
from ctfm.config.registry import register_config


@register_config
class Pillar0ClsConfig(BaseConfig):
    """Pillar-0 (Atlas) backbone + linear / attention probe — same method knobs as TAP/VoCo.

    Loads ``YalaLab/Pillar0-*`` via ``transformers.AutoModel`` (``trust_remote_code``).
    Breast MRI checkpoint expects modality ``breast_mr`` and roughly RVE geometry
    (default ``[192, 384, 384]``). CT checkpoints use ``chest_ct`` / ``abdomen_ct`` /
    ``brain_ct`` with multi-window inputs handled inside the HF model when
    ``normalize_input`` is true.
    """

    name: Literal["pillar0_cls"] = "pillar0_cls"

    pretrained_name: str = Field(
        default="YalaLab/Pillar0-BreastMRI",
        description="HF repo id or local snapshot path for Pillar-0 weights.",
    )
    modality: str = Field(
        default="breast_mr",
        description="Key passed to ``extract_vision_feats`` / Atlas (e.g. breast_mr, chest_ct).",
    )
    num_tasks: int = Field(default=1, description="Number of binary output heads.")
    training_mode: Literal["frozen_backbone", "lora", "dora", "attention_finetune", "mlp_finetune", "full_finetune"] = Field(
        default="frozen_backbone",
        description="frozen_backbone | lora | full_finetune.",
    )
    feature_mode: Literal["pooled", "spatial"] = Field(
        default="pooled",
        description=(
            "``pooled``: HF ``extract_vision_feats`` embedding (paper linear-probe path). "
            "``spatial``: Atlas multiscale activ map for AttentiveProbe / gap."
        ),
    )
    head_type: Literal["linear", "attention"] = Field(
        default="linear",
        description="``linear`` = Dropout+Linear on pooled emb; ``attention`` = AttentiveProbe.",
    )
    hidden_dim: int = Field(
        default=1152,
        description="Probe / embedding dim (Pillar-0 Atlas default 1152).",
    )
    head_dropout: float = Field(default=0.2, description="Dropout before linear classifier.")
    probe_num_layers: int = Field(default=2, description="AttentiveProbe transformer depth.")
    probe_num_heads: int = Field(default=8, description="AttentiveProbe attention heads.")
    probe_mlp_ratio: float = Field(default=4.0, description="AttentiveProbe FFN ratio.")

    lora_r: int = Field(default=16, description="LoRA rank.")
    lora_alpha: float = Field(default=32.0, description="LoRA alpha.")
    lora_dropout: float = Field(default=0.1, description="LoRA dropout.")
    lora_target_names: tuple[str, ...] = Field(
        default=("qkv", "proj", "fc1", "fc2", "q_proj", "k_proj", "v_proj", "out_proj"),
        description="Linear attribute names to adapt with LoRA.",
    )
    lora_include_pattern: str | None = Field(
        default=None,
        description="Optional regex restricting LoRA to matching module paths.",
    )
    lora_rank_stabilized: bool = Field(
        default=False,
        description="rsLoRA: scale the low-rank update by alpha / sqrt(r) instead of alpha / r.",
    )
    trust_remote_code: bool = Field(default=True, description="HF trust_remote_code.")
    normalize_input: bool = Field(
        default=True,
        description=(
            "If true, apply modality-appropriate intensity prep inside the model "
            "(MR: RATE-Evals high_contrast p20–p99 → [0,1], optional mean/std)."
        ),
    )
    mr_window_type: Literal["high_contrast", "minmax", "none"] = Field(
        default="high_contrast",
        description="MR intensity window when normalize_input and modality is breast_mr.",
    )
    apply_mr_normalization: bool = Field(
        default=False,
        description=(
            "After MR windowing, apply (x-mean)/std. RATE-Evals default is false; "
            "mean/std match configs/model/pillar0.yaml (0.289 / 0.198)."
        ),
    )
    mr_normalize_mean: float = Field(default=0.289, description="MR normalize mean after windowing.")
    mr_normalize_std: float = Field(default=0.198, description="MR normalize std after windowing.")
    ct_window_type: Literal["all", "none", "minmax", "brain", "subdural", "stroke", "bone", "soft_tissue"] = Field(
        default="all",
        description=(
            "CT intensity windows when normalize_input and modality is *_ct. "
            "``all`` = 10 anatomical + minmax (11ch, HeadCT / RATE-Evals default)."
        ),
    )
    apply_ct_normalization: bool = Field(
        default=False,
        description="After CT windowing, apply (x-mean)/std. RATE-Evals default is false.",
    )
    ct_normalize_mean: float = Field(default=0.289, description="CT normalize mean after windowing.")
    ct_normalize_std: float = Field(default=0.198, description="CT normalize std after windowing.")
    probe_init_checkpoint: str | None = Field(
        default=None,
        description="Prior frozen lin/attn ckpt for LP-FT warm-start of ``probe.*``.",
    )
    probe_init_max_iteration: int | None = Field(
        default=None,
        description=(
            "If set with a directory ``probe_init_checkpoint``, only use parent "
            "checkpoints with ``iteration <=`` this value (fair stage-1 budget)."
        ),
    )
    backbone_lr: float | None = Field(default=None, description="Full-FT backbone LR (optional split).")
    head_lr: float | None = Field(default=None, description="Full-FT head/probe LR (optional split).")
    backbone_weight_decay: float | None = Field(default=None, description="Full-FT backbone weight decay.")
    backbone_layer_decay: float | None = Field(
        default=None, description="Layer-wise LR decay of the backbone (full / partial fine-tuning); None = one backbone LR."
    )
    head_weight_decay: float | None = Field(default=None, description="Full-FT head weight decay.")
    multi_crop_abmil: bool = Field(
        default=False,
        description="If true, depth-crop bag → ABMIL/mean/… before the probe (babmil).",
    )
    num_crops: int = Field(default=4, description="Depth crops when multi_crop_abmil is set.")
    crop_depth: int = Field(
        default=96,
        description="Depth of each crop for multi_crop_abmil (full H/W kept; must divide by patch D=6).",
    )
    multi_crop_pool: Literal["abmil", "mean", "sum", "max"] = Field(
        default="abmil",
        description="Bag pooling when multi_crop_abmil is enabled.",
    )
    bag_attn_hidden: int = Field(default=128, description="Gated ABMIL hidden size.")
    max_spatial_tokens: int = Field(
        default=4096,
        ge=8,
        description=(
            "Token budget per Atlas scale for the attention / ABMIL heads: a scale with more "
            "tokens is average-pooled on its own grid (BreastMRI / HeadCT stem grid is 32³ ≈ 33k, "
            "far too many for self-attention)."
        ),
    )
