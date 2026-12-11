"""Loss functions configuration for CTFM framework."""

from typing import Literal

from pydantic import Field, NonNegativeFloat

from ctfm.config.base import BaseConfig
from ctfm.config.registry import register_config
from ctfm.losses.dice_bce_seg_loss_config import DiceBCESegLossConfig
from ctfm.type_aliases import Reduction

__all__ = [
    "DiceBCESegLossConfig",
    "MultiLabelBCELossConfig",
]


class LossConfig(BaseConfig):
    multiplier: NonNegativeFloat = Field(default=1.0, description="Loss weight for the loss.")
    arg_bindings: dict[str, str] | None = Field(default=None, description="Argument bindings for the loss.")
    display_name: str | None = Field(
        default=None, description="Custom display name for logging. If None, uses the loss class name."
    )











@register_config
class MultiLabelBCELossConfig(LossConfig):
    name: Literal["multilabel_bce"] = "multilabel_bce"
    pos_weight_list: list[float] | None = None
    reduction: Literal["masked_mean", "sum_tasks_mean_batch"] = "masked_mean"






LossConfigType = (
    MultiLabelBCELossConfig
    | DiceBCESegLossConfig
)
