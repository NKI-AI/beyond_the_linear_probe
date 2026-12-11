"""This module contains the configuration for the LR schedulers for the CTFM framework."""

from typing import Literal

from pydantic import NonNegativeFloat, NonNegativeInt, PositiveFloat, PositiveInt

from ctfm.config.base import BaseConfig
from ctfm.config.registry import register_config
from ctfm.lr_schedulers.lr_schedulers_warmup_types import LRSchedulerWarmupMethod


class LRSchedulerConfig(BaseConfig):
    """Base configuration for the LR scheduler."""

    warmup_factor: PositiveFloat = 0.0001
    warmup_iterations: NonNegativeInt = 1000
    warmup_method: LRSchedulerWarmupMethod = LRSchedulerWarmupMethod.LINEAR


@register_config
class WarmupMultiStepLRSchedulerConfig(LRSchedulerConfig):
    """Configuration for the warmup multi step LR scheduler."""

    name: Literal["warmup_multi_step"] = "warmup_multi_step"
    lr_step_size: NonNegativeInt
    num_iterations: PositiveInt
    gamma: PositiveFloat = 0.1


@register_config
class WarmupCosineLRSchedulerConfig(LRSchedulerConfig):
    """Configuration for the warmup cosine LR scheduler."""

    name: Literal["warmup_cosine"] = "warmup_cosine"
    max_iterations: PositiveInt
    end_lr: NonNegativeFloat = 0.0


LRSchedulerConfigType = WarmupMultiStepLRSchedulerConfig | WarmupCosineLRSchedulerConfig
