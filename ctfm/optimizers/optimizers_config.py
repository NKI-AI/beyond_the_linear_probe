"""Optimizer configuration for CTFM framework."""

from typing import Any, Literal

from pydantic import NonNegativeFloat, PositiveFloat
from typing_extensions import override

from ctfm.config.base import BaseConfig
from ctfm.config.registry import register_config
from ctfm.optimizers.optimizers import OptimizerType

__all__ = [
    "AdadeltaConfig",
    "AdagradConfig",
    "AdamaxConfig",
    "AdamConfig",
    "AdamWConfig",
    "DefaultOptimizerConfig",
    "OptimizerConfig",
    "OptimizerConfigType",
    "OptimizerType",
    "RMSpropConfig",
    "SGDConfig",
]


class OptimizerConfig(BaseConfig):
    """Optimizer configuration."""

    name: OptimizerType
    learning_rate: PositiveFloat = 1e-3
    weight_decay: NonNegativeFloat = 0.0

    @override
    def model_dump(self, **kwargs: Any) -> dict[str, Any]:
        kwargs["exclude"] = {"name"}
        return super().model_dump(**kwargs)


@register_config
class AdadeltaConfig(OptimizerConfig):
    """Adadelta optimizer configuration."""

    name: Literal[OptimizerType.ADADELTA] = OptimizerType.ADADELTA
    rho: PositiveFloat = 0.9
    eps: PositiveFloat = 1e-6

    # Nothing more to validate. Pydantic will validate the above fields.
    @override
    def extra_validate(self) -> None:
        return None


@register_config
class AdagradConfig(OptimizerConfig):
    """Adagrad optimizer configuration."""

    name: Literal[OptimizerType.ADAGRAD] = OptimizerType.ADAGRAD
    lr_decay: NonNegativeFloat = 0.0
    eps: PositiveFloat = 1e-10

    # Nothing more to validate. Pydantic will validate the above fields.
    @override
    def extra_validate(self) -> None:
        return None


@register_config
class AdamConfig(OptimizerConfig):
    """Adam optimizer configuration."""

    name: Literal[OptimizerType.ADAM] = OptimizerType.ADAM
    betas: tuple[PositiveFloat, PositiveFloat] = (0.9, 0.999)
    eps: PositiveFloat = 1e-8
    amsgrad: bool = False
    foreach: bool | None = None

    # Nothing more to validate. Pydantic will validate the above fields.
    @override
    def extra_validate(self) -> None:
        return None


@register_config
class AdamWConfig(OptimizerConfig):
    """AdamW optimizer configuration."""

    name: Literal[OptimizerType.ADAMW] = OptimizerType.ADAMW
    betas: tuple[PositiveFloat, PositiveFloat] = (0.9, 0.999)
    eps: PositiveFloat = 1e-8
    amsgrad: bool = False

    # Nothing more to validate. Pydantic will validate the above fields.
    @override
    def extra_validate(self) -> None:
        return None


@register_config
class AdamaxConfig(OptimizerConfig):
    """Adamax optimizer configuration."""

    name: Literal[OptimizerType.ADAMAX] = OptimizerType.ADAMAX
    betas: tuple[PositiveFloat, PositiveFloat] = (0.9, 0.999)
    eps: PositiveFloat = 1e-8

    # Nothing more to validate. Pydantic will validate the above fields.
    @override
    def extra_validate(self) -> None:
        return None


@register_config
class RMSpropConfig(OptimizerConfig):
    """RMSprop optimizer configuration."""

    name: Literal[OptimizerType.RMSPROP] = OptimizerType.RMSPROP
    alpha: PositiveFloat = 0.99
    eps: PositiveFloat = 1e-8
    momentum: NonNegativeFloat = 0.0
    centered: bool = False

    # Nothing more to validate. Pydantic will validate the above fields.
    @override
    def extra_validate(self) -> None:
        return None


@register_config
class SGDConfig(OptimizerConfig):
    """SGD optimizer configuration."""

    name: Literal[OptimizerType.SGD] = OptimizerType.SGD
    momentum: NonNegativeFloat = 0.0
    dampening: NonNegativeFloat = 0.0
    nesterov: bool = False

    # Nothing more to validate. Pydantic will validate the above fields.
    @override
    def extra_validate(self) -> None:
        if self.nesterov and self.momentum == 0.0:
            raise ValueError("Nesterov momentum requires a non-zero momentum")


OptimizerConfigType = (
    AdadeltaConfig | AdagradConfig | AdamConfig | AdamWConfig | AdamaxConfig | RMSpropConfig | SGDConfig
)
"""Union of all optimizer configurations for CTFM framework, needed for model discrimination."""

DefaultOptimizerConfig = AdamConfig()
"""Default optimizer configuration."""
