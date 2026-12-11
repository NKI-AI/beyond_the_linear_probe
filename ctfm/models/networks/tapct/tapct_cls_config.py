"""Pydantic config for :class:`~ctfm.models.networks.tapct.TapCTClsModel`."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from ctfm.config.base import BaseConfig
from ctfm.config.registry import register_config


@register_config
class TapCTClsConfig(BaseConfig):
    """TAP-CT-B-3D backbone + linear / attention probe for multilabel or binary CLS.

    Expects input volumes already in TAP-CT intensity space (HU clip ``[-1008, 822]``
    then z-score with mean ``-86.8086`` / std ``322.6347``) and spatial size with
    ``H=W=224`` (depth free, padded to ≥12 and divisible by 4 inside the model).

    Feature extraction follows the public TAP-CT sliding-window pipeline
    (https://huggingface.co/fomofo/tap-ct-b-3d): windows of ``(12, 224, 224)`` with
    ``reshape=True`` patch tokens merged into a 3-D feature map, then pooled by
    the chosen head.
    """

    name: Literal["tapct_cls"] = "tapct_cls"

    pretrained_name: str = Field(
        default="fomofo/tap-ct-b-3d",
        description="Hugging Face model id or local path for TAP-CT weights.",
    )
    num_tasks: int = Field(default=1, description="Number of binary output heads.")
    training_mode: Literal["frozen_backbone", "lora", "dora", "attention_finetune", "mlp_finetune", "full_finetune"] = Field(
        default="frozen_backbone",
        description="frozen_backbone | lora | full_finetune.",
    )
    feature_mode: Literal["sliding_window", "multi_crop_cls"] = Field(
        default="multi_crop_cls",
        description=(
            "``multi_crop_cls``: paper CLS path — sliding ``roi_size`` windows over full volume, "
            "pooler CLS per window, then mean/ABMIL. ``sliding_window``: MONAI inferer on "
            "reshape patch features (segmentation-style)."
        ),
    )
    roi_size: tuple[int, int, int] = Field(
        default=(12, 224, 224),
        description="Sliding-window / crop ROI (D, H, W).",
    )
    sw_overlap: float = Field(
        default=0.75,
        description="Sliding-window overlap in [0, 1). TAP-CT HF/paper demo uses 0.75.",
    )
    sw_batch_size: int = Field(default=4, description="Windows encoded per backbone step.")
    num_crops: int = Field(
        default=4,
        description="Sparse depth crops when cover_full_volume=False (legacy; not paper).",
    )
    cover_full_volume: bool = Field(
        default=True,
        description=(
            "If True (paper), tile depth with stride from sw_overlap so every slice is covered "
            "in train and eval. If False, use num_crops sparse windows."
        ),
    )
    max_train_windows: int | None = Field(
        default=None,
        description=(
            "Training only: if the full-coverage tiling yields more windows than this, use a "
            "random subset of that size (eval always uses every window). Bounds activation "
            "memory for lora/full_finetune on long volumes (e.g. 300+ thin slices)."
        ),
    )

    head_type: Literal["linear", "attention"] = Field(
        default="linear",
        description="``linear`` = GAP + Linear; ``attention`` = AttentiveProbe on the feature map.",
    )
    hidden_dim: int = Field(default=768, description="Probe hidden size (TAP-CT-B embed dim = 768).")
    head_dropout: float = Field(default=0.2, description="Dropout before the linear classifier.")
    probe_num_layers: int = Field(default=2, description="AttentiveProbe transformer depth.")
    probe_num_heads: int = Field(default=8, description="AttentiveProbe attention heads.")
    probe_mlp_ratio: float = Field(default=4.0, description="AttentiveProbe FFN ratio.")

    lora_r: int = Field(default=16, description="LoRA rank.")
    lora_alpha: float = Field(default=32.0, description="LoRA alpha.")
    lora_dropout: float = Field(default=0.1, description="LoRA dropout.")
    lora_target_names: tuple[str, ...] = Field(
        default=("qkv", "proj", "fc1", "fc2"),
        description="ViT Linear attribute names to adapt (TAP-CT blocks).",
    )
    lora_include_pattern: str | None = Field(
        default=None,
        description="Optional regex restricting LoRA to matching module paths (e.g. late blocks).",
    )
    lora_rank_stabilized: bool = Field(
        default=False,
        description="rsLoRA: scale the low-rank update by alpha / sqrt(r) instead of alpha / r.",
    )
    trust_remote_code: bool = Field(default=True, description="HF trust_remote_code for TAP-CT.")
    normalize_input: bool = Field(
        default=True,
        description=(
            "If true, clip HU to [-1008, 822] and apply TAP-CT z-score inside the model. "
            "Set false when YAML already applies that normalization."
        ),
    )
    probe_init_checkpoint: str | None = Field(
        default=None,
        description=(
            "Optional path to a prior frozen-linear (or compatible) checkpoint / experiment "
            "dir. Loads matching ``probe.*`` weights for LP-FT warm-start before LoRA training."
        ),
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
        description=(
            "If true (requires ``feature_mode=multi_crop_cls``), pool per-window CLS with "
            "gated ABMIL (TAP-CT paper classification head) / mean / sum / max."
        ),
    )
    multi_crop_pool: Literal["abmil", "mean", "sum", "max"] = Field(
        default="abmil",
        description="Bag pooling when ``multi_crop_abmil`` is enabled.",
    )
    bag_attn_hidden: int = Field(
        default=128,
        description="Hidden size for gated ABMIL when ``multi_crop_pool=abmil``.",
    )
