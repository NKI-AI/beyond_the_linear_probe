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

from typing import Literal

from pydantic import Field, PositiveFloat

from ctfm.config.registry import register_config
from ctfm.data.transforms.masking.masking_config import (
    MaskGeneratorConfig,
    MaskingType,
)


class BlockMaskGeneratorBaseConfig(MaskGeneratorConfig):
    """Base configuration for block-based mask generators.

    Args:
        cyclic_shift: Whether to cyclically shift the block mask randomly along its axes.
    """

    cyclic_shift: bool = Field(default=False, description="Whether to roll block mask randomly over its axes.")


@register_config
class BlockMaskGenerator2dConfig(BlockMaskGeneratorBaseConfig):
    """Configuration for 2D block masking.

    Args:
        aspect_ratio_range: Range ``(min, max)`` for sampling the height-to-width aspect ratio.
    """

    name: Literal[MaskingType.BlockMasking2d] = MaskingType.BlockMasking2d
    aspect_ratio_range: tuple[PositiveFloat, PositiveFloat] = Field(
        default=(3 / 4, 4 / 3), description="Range for sampling height-to-width aspect ratio of the mask."
    )


@register_config
class BlockMaskGenerator3dConfig(BlockMaskGeneratorBaseConfig):
    """Configuration for 3D block masking.

    Args:
        aspect_ratio_range_hw: Range ``(min, max)`` for sampling the height-to-width aspect ratio.
        area_bias: Parameters ``(alpha, beta)`` of a Beta distribution controlling the
            area-to-depth tradeoff.
    """

    name: Literal[MaskingType.BlockMasking3d] = MaskingType.BlockMasking3d
    aspect_ratio_range_hw: tuple[PositiveFloat, PositiveFloat] = Field(
        default=(3 / 4, 4 / 3), description="Range for sampling height-to-width aspect ratio of the mask."
    )
    area_bias: tuple[PositiveFloat, PositiveFloat] = Field(
        default=(1.0, 1.0),
        description="Parameters of a beta distribution to bias the sampling of area size relative to depth.",
    )


@register_config
class InverseBlockMaskGenerator2dConfig(BlockMaskGenerator2dConfig):
    """Configuration for 2D inverse block masking."""

    name: Literal[MaskingType.InverseBlockMasking2d] = MaskingType.InverseBlockMasking2d


@register_config
class InverseBlockMaskGenerator3dConfig(BlockMaskGenerator3dConfig):
    """Configuration for 3D inverse block masking."""

    name: Literal[MaskingType.InverseBlockMasking3d] = MaskingType.InverseBlockMasking3d
