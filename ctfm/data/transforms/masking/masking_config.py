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
from ctfm.config.base import BaseConfig
from ctfm.type_aliases.enum_types import CTFMEnum


class MaskingType(CTFMEnum):
    BlockMasking2d = "block_masking_2d"
    BlockMasking3d = "block_masking_3d"
    InverseBlockMasking2d = "inverse_block_masking_2d"
    InverseBlockMasking3d = "inverse_block_masking_3d"
    RandomMasking2d = "random_masking_2d"
    RandomMasking3d = "random_masking_3d"


class MaskGeneratorConfig(BaseConfig):
    """Base configuration for mask generator strategies.

    Contains only strategy parameters. Spatial parameters (``input_size``) are passed
    to the generator at call time by the consuming transform.

    Args:
        name: Masking strategy identifier.
    """

    name: MaskingType
