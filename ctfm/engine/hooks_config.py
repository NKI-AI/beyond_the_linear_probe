"""Configuration for hooks in CTFM framework."""

from typing import Literal

from pydantic import Field, NonNegativeFloat, PositiveInt

from ctfm.config.base import BaseConfig
from ctfm.config.registry import register_config
from ctfm.engine.hooks import HookTypes
from ctfm.type_aliases import MinMax


class HookConfig(BaseConfig):
    """Configuration for hooks."""

    pass


class BaseLoggingHookConfig(HookConfig):
    """Configuration for base logging hook."""

    log_interval: PositiveInt = Field(default=10, description="Number of iterations between logging.")
    log_metrics: bool = Field(default=True, description="Whether to log metrics.")


@register_config
class LoggingHookConfig(BaseLoggingHookConfig):
    """Configuration for LoggingHook."""

    name: Literal[HookTypes.LOGGING] = HookTypes.LOGGING
    log_dir: str = Field(
        default="logs", description="Directory to save logs. This is relative to the experiment directory."
    )


@register_config
class TensorBoardLoggingHookConfig(BaseLoggingHookConfig):
    """Configuration for TensorBoardLoggingHook."""

    name: Literal[HookTypes.TENSORBOARD_LOGGING] = HookTypes.TENSORBOARD_LOGGING
    log_dir: str = Field(
        default="tensorboard", description="Directory to save logs. This is relative to the experiment directory."
    )
    max_hparam_items: PositiveInt = Field(default=2000, description="Maximum number of hyperparameters to log.")


@register_config
class WandbLoggingHookConfig(BaseLoggingHookConfig):
    """Configuration for WandbLoggingHook."""

    name: Literal[HookTypes.WANDB_LOGGING] = HookTypes.WANDB_LOGGING
    log_dir: str = Field(
        default="wandb", description="Directory for wandb run files. Relative to the experiment directory."
    )
    project: str | None = Field(default=None, description="W&B project name. If None, uses wandb default or env.")
    entity: str | None = Field(default=None, description="W&B entity (team/user). If None, uses wandb default or env.")
    max_hparam_items: PositiveInt = Field(default=2000, description="Maximum number of hyperparameters to log.")


@register_config
class CheckpointHookConfig(HookConfig):
    """Configuration for CheckpointHook."""

    name: Literal[HookTypes.CHECKPOINT] = HookTypes.CHECKPOINT
    save_interval: PositiveInt = Field(default=1000, description="Number of iterations between checkpoints.")
    save_best: bool = Field(
        default=True, description="Whether to save the best checkpoint based on the monitor metric."
    )
    monitor_metric: str | None = Field(default=None, description="Metric to monitor. If None, no metric is monitored.")
    mode: Literal[MinMax.MIN, MinMax.MAX] = Field(
        default=MinMax.MIN, description="Direction for choosing a 'better' scalar value. Can be 'min' or 'max'."
    )
    max_checkpoints: PositiveInt = Field(default=5, description="Maximum number of periodic checkpoints to keep.")
    best_metrics: list[str] | None = Field(
        default=None,
        description=(
            "Independent maximize metrics. Each keeps its own best checkpoint and is never "
            "pruned because another metric improved. Falls back to monitor_metric when unset."
        ),
    )
    trainable_only: bool = Field(
        default=False,
        description=(
            "Save only parameters with requires_grad (plus buffers). Frozen/LoRA runs then do not "
            "write the foundation-model backbone at every save; resume loads such checkpoints non-strictly."
        ),
    )
    keep_iterations: list[int] | None = Field(
        default=None,
        description="Periodic checkpoint iterations never removed by max_checkpoints rotation (warm-start parents).",
    )


@register_config
class EarlyStoppingHookConfig(HookConfig):
    """Configuration for EarlyStoppingHook."""

    name: Literal[HookTypes.EARLY_STOPPING] = HookTypes.EARLY_STOPPING
    monitor_metric: str | None = Field(default=None, description="Metric to monitor. If None, no metric is monitored.")
    mode: Literal[MinMax.MIN, MinMax.MAX] = Field(
        default=MinMax.MIN, description="Direction for choosing a 'better' scalar value. Can be 'min' or 'max'."
    )
    patience: PositiveInt = Field(default=10, description="Number of iterations with no improvement before stopping.")
    min_delta: NonNegativeFloat = Field(
        default=0.0, description="Minimum change in the monitored quantity to qualify as an improvement."
    )


@register_config
class ValidationCaseJsonHookConfig(HookConfig):
    """Configuration for ValidationCaseJsonHook."""

    name: Literal[HookTypes.VALIDATION_CASE_JSON] = HookTypes.VALIDATION_CASE_JSON
    output_dir: str = Field(
        default="val_case_metrics",
        description="Directory (relative to experiment dir) where per-case validation files are written.",
    )
    write_csv: bool = Field(
        default=False,
        description="Write logits.csv (case_id, split, task, label, logit, probability) every validation.",
    )
    write_json: bool = Field(
        default=True,
        description="Write the legacy per-dataset JSON dump.",
    )


HookConfigType = (
    LoggingHookConfig
    | TensorBoardLoggingHookConfig
    | WandbLoggingHookConfig
    | CheckpointHookConfig
    | EarlyStoppingHookConfig
    | ValidationCaseJsonHookConfig
)
"""Type of hook configuration."""
