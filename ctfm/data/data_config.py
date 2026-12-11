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

"""Data configuration for CTFM framework.

Contains the configuration for the data container such as for training.
"""

from typing import Literal

from pydantic import Field
from typing_extensions import override

from ctfm.config.base import BaseConfig
from ctfm.config.registry import register_config
from ctfm.data.dataloaders_config import (
    DataLoaderConfigType,
    DefaultDataLoaderConfig,
)
from ctfm.data.datasets_config import DatasetConfigType

__all__ = ["DataConfig", "DataConfigType", "TrainerDataConfig"]


class DataConfig(BaseConfig):
    """Base configuration for data containers."""

    pass


@register_config
class TrainerDataConfig(DataConfig):
    """Container for training & validation datasets, dataloaders."""

    training_datasets: list[DatasetConfigType] = Field(default_factory=list, description="Training datasets.")
    """The training datasets."""
    validation_datasets: list[DatasetConfigType] | None = Field(
        default=None, description="Validation datasets (optional)."
    )
    """The validation datasets."""
    training_dataloader: DataLoaderConfigType = Field(
        default_factory=lambda: DefaultDataLoaderConfig,
        discriminator="name",
        description="Training dataloader configuration.",
    )
    """The training dataloader."""
    validation_dataloaders: list[DataLoaderConfigType] | None = Field(
        default=None, description="Validation dataloader configuration (optional)."
    )
    """The validation dataloaders."""

    infinite_sampler_weights: list[float] | None = Field(
        default=None,
        description=(
            "Explicit sampling probabilities for :class:`~ctfm.data.samplers.WeightedInfiniteSampler`, "
            "one weight per training dataset (same order as ``training_datasets``). "
            "If set, overrides ``infinite_sampler_weight_mode``."
        ),
    )
    infinite_sampler_weight_mode: Literal["uniform", "inverse_frequency"] = Field(
        default="uniform",
        description=(
            "How to choose per-dataset sampling weights when ``infinite_sampler_weights`` is unset. "
            "``uniform`` uses equal probability per dataset. ``inverse_frequency`` uses "
            ":func:`~ctfm.data.task_sampling_weights.compute_inverse_frequency_weights` "
            "from dataset lengths, optionally scaled by ``infinite_sampler_dataset_groups`` "
            "and ``infinite_sampler_group_multipliers``."
        ),
    )
    infinite_sampler_dataset_groups: list[str] | None = Field(
        default=None,
        description=(
            "Optional parallel tags (e.g. ``amos``, ``covid_ct``, ``luna25``) for each training dataset, "
            "used only when ``infinite_sampler_weight_mode`` is ``inverse_frequency``."
        ),
    )
    infinite_sampler_group_multipliers: dict[str, float] | None = Field(
        default=None,
        description="Optional per-tag multipliers after inverse-frequency scaling (see ``infinite_sampler_dataset_groups``).",
    )

    @override
    def extra_validate(self) -> None:
        """Validate the trainer data configuration."""
        if self.validation_datasets:
            if not self.validation_dataloaders:
                raise ValueError(
                    "At least one validation dataloader needs to be setup when using a validation dataset."
                )

            num_val_dataloaders = len(self.validation_dataloaders)
            num_val_datasets = len(self.validation_datasets)
            if num_val_dataloaders != 1 and num_val_dataloaders != num_val_datasets:
                raise ValueError(
                    "Either one validation dataloader has to be setup for all validation datasets, or the number of "
                    f"dataloaders has to equal the number of datasets. \nNumber of datasets: '{num_val_datasets}'\n"
                    f"Number of dataloaders: '{num_val_dataloaders}'"
                )

        n_train = len(self.training_datasets)
        if self.infinite_sampler_weights is not None and n_train > 0:
            if len(self.infinite_sampler_weights) != n_train:
                raise ValueError(
                    f"infinite_sampler_weights length ({len(self.infinite_sampler_weights)}) must match "
                    f"training_datasets length ({n_train})."
                )
        if self.infinite_sampler_dataset_groups is not None and n_train > 0:
            if len(self.infinite_sampler_dataset_groups) != n_train:
                raise ValueError(
                    f"infinite_sampler_dataset_groups length ({len(self.infinite_sampler_dataset_groups)}) "
                    f"must match training_datasets length ({n_train})."
                )


DataConfigType = TrainerDataConfig
"""Data configuration for the CTFM framework."""
