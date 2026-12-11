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


class RandomMaskingGeneratorConfig(MaskGeneratorConfig):
    """Base configuration for random block masking generators.

    Args:
        min_num_patches: Minimum number of patches to mask in a single random block.
        min_aspect_height_width: Minimum ratio for sampling height-to-width aspect ratio.
        max_aspect_height_width: Maximum ratio for sampling height-to-width aspect ratio.
    """

    min_num_patches: int = Field(..., description="Minimum number of patches to mask in a single random block.")
    min_aspect_height_width: PositiveFloat = Field(
        default=0.3, description="Minimum ratio for sampling height-to-width aspect ratio."
    )
    max_aspect_height_width: PositiveFloat | None = Field(
        default=None, description="Maximum ratio for sampling height-to-width aspect ratio."
    )


@register_config
class RandomMaskingGenerator2dConfig(RandomMaskingGeneratorConfig):
    """Configuration for 2D random block masking."""

    name: Literal[MaskingType.RandomMasking2d] = MaskingType.RandomMasking2d


@register_config
class RandomMaskingGenerator3dConfig(RandomMaskingGeneratorConfig):
    """Configuration for 3D random block masking.

    Args:
        min_aspect_height_depth: Minimum ratio for sampling height-to-depth aspect ratio.
        max_aspect_height_depth: Maximum ratio for sampling height-to-depth aspect ratio.
    """

    name: Literal[MaskingType.RandomMasking3d] = MaskingType.RandomMasking3d
    min_aspect_height_depth: PositiveFloat = Field(
        default=0.3, description="Minimum ratio for sampling height-to-depth aspect ratio."
    )
    max_aspect_height_depth: PositiveFloat | None = Field(
        default=0.4, description="Maximum ratio for sampling height-to-depth aspect ratio."
    )
