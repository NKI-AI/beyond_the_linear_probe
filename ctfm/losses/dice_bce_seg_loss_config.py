"""Configuration for :class:`~ctfm.losses.DiceBCESegLoss`.

Inherits from :class:`~ctfm.config.base.BaseConfig` directly (rather than
``LossConfig``) to avoid the circular import that would occur if it imported
from ``losses_config.py``, which itself needs to import this module to extend
its ``LossConfigType`` union.  All necessary ``LossConfig`` fields are
replicated here.
"""

from typing import Literal

from pydantic import Field, NonNegativeFloat

from ctfm.config.base import BaseConfig
from ctfm.config.registry import register_config


@register_config
class DiceBCESegLossConfig(BaseConfig):
    """Configuration for the auxiliary Dice + BCE segmentation loss.

    This loss is intended as a secondary training signal alongside the primary
    classification loss (e.g. :class:`~ctfm.losses.AsymmetricLoss`).
    Set ``multiplier`` to balance its contribution relative to the classification
    loss (typical values: 0.1–0.5).

    Replicated fields from ``LossConfig``:
    - ``multiplier``   – overall loss weight applied by the framework
    - ``arg_bindings`` – maps compute() parameter names to batch/output keys
    - ``display_name`` – custom label for TensorBoard / logging

    Expected ``arg_bindings`` keys:
    - ``seg_preds``   → model output key for segmentation logits
    - ``seg_targets`` → batch key for binary segmentation targets
    - ``seg_mask``    → batch key for boolean availability mask

    Parameters
    ----------
    dice_weight:
        Relative weight of the Dice component within this loss.  Default 1.0.
    bce_weight:
        Relative weight of the BCE component within this loss.  Default 1.0.
    smooth:
        Dice smoothing constant to prevent zero-division.  Default 1.0.
    multiplier:
        Global weight applied to the entire combined seg loss.  For auxiliary
        use, values in [0.1, 0.5] work well (the classification loss dominates).
    """

    name: Literal["dice_bce_seg"] = "dice_bce_seg"

    # LossConfig fields (replicated to avoid circular import)
    multiplier: NonNegativeFloat = Field(
        default=1.0,
        description=(
            "Overall loss weight.  For auxiliary use set to 0.1–0.5 to keep " "the classification loss dominant."
        ),
    )
    arg_bindings: dict[str, str] | None = Field(
        default_factory=lambda: {
            "seg_preds": "seg_preds",
            "seg_targets": "seg_targets",
            "seg_mask": "seg_mask",
        },
        description="Mapping from loss argument names to batch/output context keys.",
    )
    display_name: str | None = Field(default=None, description="Custom display name for logging.")

    dice_weight: float = Field(
        default=1.0,
        description="Weight of the Dice component (within this loss).",
        ge=0.0,
    )
    bce_weight: float = Field(
        default=1.0,
        description="Weight of the BCE component (within this loss).",
        ge=0.0,
    )
    smooth: float = Field(
        default=1.0,
        description="Smoothing constant ε in Dice numerator/denominator.",
        gt=0.0,
    )
