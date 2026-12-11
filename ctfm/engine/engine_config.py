"""Engine configuration module for CTFM framework."""

from pydantic import Field

from ctfm.config.base import BaseConfig
from ctfm.engine.hooks_config import HookConfigType
from ctfm.fabric.fabric_config import FabricSettingsConfig
from ctfm.models.networks.networks_config_types import ModelConfigType
from ctfm.trainers import TrainerConfigType


class DefaultConfig(BaseConfig):
    """Default configuration for CTFM framework."""

    # Fabric settings
    fabric: FabricSettingsConfig = Field(default_factory=FabricSettingsConfig)
    """Fabric settings."""

    # Trainer settings
    trainer: TrainerConfigType = Field(...)
    """Trainer settings."""

    # Model settings
    model: ModelConfigType = Field(..., discriminator="name")
    """Model settings."""

    # Additional models settings. Models that are not the main model.
    additional_models: dict[str, ModelConfigType] = Field(default_factory=dict)
    """Additional models settings."""

    # Validation settings
    # TODO: add validation settings
    # validation: ValidationConfig = Field(default_factory=ValidationConfig)

    # Hooks settings
    hooks: dict[str, HookConfigType] = Field(default_factory=dict)
    """Hooks settings."""
