"""Pydantic config for :class:`~ctfm.models.networks.seg_probe.seg_probe.SegProbeModel`."""

from __future__ import annotations

from typing import Literal

from pydantic import Field
from typing_extensions import override

from ctfm.config.base import BaseConfig
from ctfm.config.registry import register_config


@register_config
class SegProbeConfig(BaseConfig):
    """Segmentation probe on TAP-CT or SPECTRE: linear / decoder head; frozen, LoRA, DoRA or full fine-tune.

    Input ``data`` is ``(B, 1, D, H, W)`` in the dataset's intensity space: raw HU
    for ``tapct`` (normalised inside), ``[0, 1]`` (HU window -1000..1000) for
    ``spectre``. Training batches are ``roi_size`` crops; validation passes whole
    volumes with ``seg_target`` / ``seg_mask`` (``batch_keys.input_kwargs``) and the
    model returns per-case Dice only.
    """

    name: Literal["seg_probe"] = "seg_probe"
    backbone: Literal["tapct", "spectre", "jolia"] = Field(default="tapct")
    pretrained_name: str | None = Field(default=None, description="HF id / local path; None = backbone default.")
    num_classes: int = Field(default=1, ge=1, description="Output channels (= dataset channels).")
    head_type: Literal["linear", "decoder"] = Field(default="linear")
    taps: list[int] | None = Field(
        default=None, description="0-based blocks whose tokens feed the head; None = backbone default (4 taps)."
    )
    roi_size: tuple[int, int, int] = Field(
        default=(12, 224, 224), description="(D, H, W) window: TAP-CT (12, 224, 224); SPECTRE (64, 128, 128)."
    )
    sw_overlap: float = Field(default=0.5, ge=0.0, lt=1.0)
    sw_batch_size: int = Field(default=2, ge=1)
    training_mode: Literal["frozen_backbone", "lora", "dora", "full_finetune"] = Field(default="frozen_backbone")
    lora_r: int = Field(default=8, ge=1)
    lora_alpha: float = Field(default=16.0)
    lora_dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    lora_target_names: tuple[str, ...] | None = Field(default=None, description="None = backbone default (qkv | q,kv).")
    lora_include_pattern: str | None = Field(default=None, description="Regex on module paths (late blocks for lorag).")
    decoder_channels: int = Field(default=128, ge=16)
    head_init_checkpoint: str | None = Field(default=None, description="Warm-start ``head.*`` from this run / file.")
    head_init_max_iteration: int | None = Field(default=None)
    backbone_lr: float | None = Field(default=None)
    head_lr: float | None = Field(default=None)
    backbone_weight_decay: float | None = Field(default=None)
    head_weight_decay: float | None = Field(default=None)
    trust_remote_code: bool = Field(default=True)
    random_init: bool = Field(
        default=False, description="Re-initialize the backbone at random (control without pretraining); needs full_finetune."
    )
    dice_threshold: float = Field(default=0.5, gt=0.0, lt=1.0)
    class_values: list[list[int]] | None = Field(
        default=None,
        description=(
            "Per output class, the label-map values that count as foreground; lets whole-volume evaluation take a "
            "(1, D, H, W) uint8 label map (dataset target_format: labelmap) instead of a C-channel one-hot volume."
        ),
    )
    sw_output_device: Literal["cpu", "same"] = Field(
        default="cpu", description="Where sliding-window logits are stitched; 'cpu' keeps the GPU for windows and per-class Dice."
    )

    @override
    def extra_validate(self) -> None:
        if self.backbone == "spectre" and tuple(self.roi_size) != (64, 128, 128):
            raise ValueError("seg_probe: SPECTRE windows must be (64, 128, 128) (D, H, W); its ViT has a fixed crop size")
        if self.backbone == "jolia" and tuple(self.roi_size) != (192, 192, 192):
            raise ValueError("seg_probe: Jolia windows must be (192, 192, 192); its Atlas layout is fixed at 192^3")
        if self.training_mode == "full_finetune" and (self.backbone_lr is None) != (self.head_lr is None):
            raise ValueError("seg_probe: set both backbone_lr and head_lr or neither")
        if self.class_values is not None and len(self.class_values) != self.num_classes:
            raise ValueError(f"seg_probe: class_values has {len(self.class_values)} entries for num_classes={self.num_classes}")
