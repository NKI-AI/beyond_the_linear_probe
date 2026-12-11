# Copyright 2025 AI for Oncology Research Group. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Training configuration for CTFM framework."""

from pydantic import Field, NonNegativeFloat, PositiveInt
from typing_extensions import override

from ctfm.common.additional_model_call_config import AdditionalModelCallConfig
from ctfm.config.base import BaseConfig
from ctfm.config.registry import register_config
from ctfm.data.data_config import TrainerDataConfig
from ctfm.losses.losses_config import LossConfigType
from ctfm.lr_schedulers import LRSchedulerConfigType
from ctfm.metrics.metrics_config import MetricConfigType
from ctfm.optimizers import DefaultOptimizerConfig, OptimizerConfigType
from ctfm.visualization.visualization_config import (
    VisualizationConfigType,
)

__all__ = ["TrainingConfig", "ValidationSettingsConfig"]


@register_config
class ValidationSettingsConfig(BaseConfig):
    """Validation configuration."""

    validation_interval: PositiveInt
    compute_losses: bool = False
    metrics: list[MetricConfigType] = Field(default_factory=list, description="List of metrics to compute.")
    visualizations: list[VisualizationConfigType] = Field(
        default_factory=list, description="List of visualizations to compute."
    )

    @override
    def extra_validate(self) -> None:
        """Validate the validation settings configuration."""

        if self.validation_interval is not None and self.validation_interval % 10 != 0:
            raise ValueError("Validation interval must be a multiple of 10")


class TrainingConfig(BaseConfig):
    """Training configuration."""

    optimizer: OptimizerConfigType = Field(
        default_factory=lambda: DefaultOptimizerConfig, discriminator="name", description="Optimizer configuration."
    )

    lr_scheduler: LRSchedulerConfigType | None = Field(
        default_factory=lambda: None,
        discriminator="name",
        description="Learning rate scheduler configuration (optional).",
    )

    # Training parameters
    num_iterations: PositiveInt = Field(default=100, description="Number of training iterations.")

    # Other training settings
    gradient_clipping: NonNegativeFloat = Field(default=0.0, description="Gradient clipping.")
    gradient_accumulation_steps: PositiveInt = Field(default=1, description="Gradient accumulation steps.")

    # Dataset settings
    data: TrainerDataConfig = Field(default_factory=lambda: TrainerDataConfig, description="Trainer data configuration")

    # Loss settings
    losses: list[LossConfigType] = Field(
        default_factory=list, description="List of loss functions with parameters and weights."
    )

    # Validation settings
    validation_settings: ValidationSettingsConfig | None = Field(
        default=None,
        description="Validation configuration controlling metrics, losses, and visualizations.",
    )

    # Additional model calls settings
    additional_model_calls: list[AdditionalModelCallConfig] = Field(
        default_factory=list,
        description=(
            "Ordered list of explicit calls to `additional_models`. "
            "If `additional_models` is non-empty, you should specify this list to avoid implicit behavior."
        ),
    )
