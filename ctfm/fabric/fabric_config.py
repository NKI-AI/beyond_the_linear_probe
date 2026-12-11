"""Fabric configuration for CTFM framework."""

from pydantic import Field

from ctfm.config.base import BaseConfig
from ctfm.fabric.fabric_types import (
    FabricAcceleratorType,
    FabricPrecisionType,
    FabricStrategyType,
)


class FabricSettingsConfig(BaseConfig):
    """Fabric configuration for CTFM framework."""

    accelerator: FabricAcceleratorType | None = Field(default=FabricAcceleratorType.AUTO)
    """Accelerator type."""
    strategy: FabricStrategyType | None = Field(default=FabricStrategyType.AUTO)
    """Strategy type."""
    precision: FabricPrecisionType | None = Field(default=FabricPrecisionType.FP32)
    """Precision type."""
