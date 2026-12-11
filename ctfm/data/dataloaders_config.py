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

"""DataLoader configuration for CTFM framework."""

from typing import Any, Callable, Literal

from pydantic import Field, NonNegativeInt, PositiveInt
from typing_extensions import override

from ctfm.config.base import BaseConfig
from ctfm.config.registry import register_config
from ctfm.data.collate_config import CollateFnConfigType
from ctfm.data.dataloaders import DataLoaderType
from ctfm.data.policies_config import StagingSettingsConfig
from ctfm.data.transforms_config import TransformConfigType

__all__ = [
    "AcceleratedDataLoaderConfig",
    "BaseDataLoaderConfig",
    "DataLoaderConfig",
    "DataLoaderConfigType",
    "DefaultDataLoaderConfig",
]


class BaseDataLoaderConfig(BaseConfig):

    batch_size: PositiveInt = Field(default=1, description="Batch size for the dataloader. Default is 1.")
    pin_memory: bool = Field(
        default=False, description="Whether to pin memory for faster CPU to GPU transfer. Default is False."
    )
    num_workers: NonNegativeInt = Field(default=0, description="Number of workers for the dataloader. Default is 0.")
    collate_fn: CollateFnConfigType | None = Field(
        default=None, description="Collate function for the dataloader. Default is None."
    )
    prefetch_factor: PositiveInt | None = Field(
        default=None, description="Number of batches to be prefetched per worker. Default is None."
    )


@register_config
class DataLoaderConfig(BaseDataLoaderConfig):

    name: Literal[DataLoaderType.DATALOADER] = DataLoaderType.DATALOADER


@register_config
class AcceleratedDataLoaderConfig(DataLoaderConfig):

    name: Literal[DataLoaderType.ACCELERATED_DATALOADER] = DataLoaderType.ACCELERATED_DATALOADER
    device_transforms: TransformConfigType | list[TransformConfigType] | None = Field(
        default=None, description="Transforms to be applied on the target device."
    )
    enable_async: bool = Field(default=True, description="Enable async operations if supported by device.")
    double_buffer: bool = Field(default=False, description="Enable double buffering for async operations.")
    staging_settings: StagingSettingsConfig | None = Field(
        default_factory=StagingSettingsConfig, description="Staging settings for batch processing and padding policies."
    )

    @override
    def extra_validate(self) -> None:
        if self.double_buffer and not self.enable_async:
            raise ValueError("Double buffering requires async operations to be enabled.")
        return None


DataLoaderConfigType = DataLoaderConfig | AcceleratedDataLoaderConfig
"""The type of the data loader configuration."""

DefaultDataLoaderConfig = DataLoaderConfig
"""The default data loader configuration."""
