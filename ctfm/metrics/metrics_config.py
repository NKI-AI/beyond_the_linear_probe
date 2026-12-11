"""Metric configuration for CTFM framework."""

from typing import Literal

from pydantic import Field

from ctfm.config.base import BaseConfig
from ctfm.config.registry import register_config

__all__ = [
    "AccuracyMetricConfig",
    "AUROCMetricConfig",
    "BalancedAccuracyMetricConfig",
    "CVPR26BinaryEvalMetricConfig",
    "CVPR26JointEvalMetricConfig",
    "CVPR26LeaderboardMetricConfig",
    "CVPR26PerTaskEvalMetricConfig",
    "MetricConfig",
    "MetricConfigType",
    "SegDiceMetricConfig",
    "TensorMeanMetricConfig",
    "TensorNormMetricConfig",
]


class MetricConfig(BaseConfig):
    arg_bindings: dict[str, str] | None = Field(default=None, description="Argument bindings for the metric.")
    display_name: str | None = Field(
        default=None, description="Custom display name for logging. If None, uses the metric class name."
    )


@register_config
class TensorMeanMetricConfig(MetricConfig):
    name: Literal["mean"] = "mean"


@register_config
class TensorNormMetricConfig(MetricConfig):
    name: Literal["norm"] = "norm"
    p: float = 2.0


@register_config
class AccuracyMetricConfig(MetricConfig):
    name: Literal["accuracy"] = "accuracy"


@register_config
class AUROCMetricConfig(MetricConfig):
    name: Literal["auroc"] = "auroc"
    task_names: list[str] | None = None


@register_config
class BalancedAccuracyMetricConfig(MetricConfig):
    name: Literal["balanced_accuracy"] = "balanced_accuracy"
    task_names: list[str] | None = None


@register_config
class CVPR26PerTaskEvalMetricConfig(MetricConfig):
    name: Literal["cvpr26_per_task_eval"] = "cvpr26_per_task_eval"
    task_name: str
    optimize_threshold: bool = False
    threshold_steps: int = 51


@register_config
class CVPR26BinaryEvalMetricConfig(MetricConfig):
    name: Literal["cvpr26_binary_eval"] = "cvpr26_binary_eval"
    group_value: str | None = None


@register_config
class CVPR26JointEvalMetricConfig(MetricConfig):
    name: Literal["cvpr26_joint_eval"] = "cvpr26_joint_eval"
    task_names: list[str] | None = None
    optimize_balanced_threshold: bool = False
    threshold_steps: int = 101


@register_config
class CVPR26LeaderboardMetricConfig(MetricConfig):
    name: Literal["cvpr26_leaderboard"] = "cvpr26_leaderboard"


@register_config
class SegDiceMetricConfig(MetricConfig):
    """Epoch-level mean Dice over cases, per class and macro (``dice/<class>``, ``<display_name>``)."""

    name: Literal["seg_dice"] = "seg_dice"
    class_names: list[str] | None = None


MetricConfigType = (
    TensorMeanMetricConfig
    | TensorNormMetricConfig
    | AccuracyMetricConfig
    | AUROCMetricConfig
    | BalancedAccuracyMetricConfig
    | CVPR26PerTaskEvalMetricConfig
    | CVPR26BinaryEvalMetricConfig
    | CVPR26JointEvalMetricConfig
    | CVPR26LeaderboardMetricConfig
    | SegDiceMetricConfig
)
