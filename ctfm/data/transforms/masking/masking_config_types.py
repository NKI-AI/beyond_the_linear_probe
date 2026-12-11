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
from typing import Annotated

from pydantic import Discriminator, Tag

from ctfm.data.transforms.masking.block_masking_config import (
    BlockMaskGenerator2dConfig,
    BlockMaskGenerator3dConfig,
    InverseBlockMaskGenerator2dConfig,
    InverseBlockMaskGenerator3dConfig,
)
from ctfm.data.transforms.masking.masking_config import MaskingType
from ctfm.data.transforms.masking.random_masking_config import (
    RandomMaskingGenerator2dConfig,
    RandomMaskingGenerator3dConfig,
)

MaskingConfigType = Annotated[
    Annotated[BlockMaskGenerator2dConfig, Tag(MaskingType.BlockMasking2d)]
    | Annotated[BlockMaskGenerator3dConfig, Tag(MaskingType.BlockMasking3d)]
    | Annotated[InverseBlockMaskGenerator2dConfig, Tag(MaskingType.InverseBlockMasking2d)]
    | Annotated[InverseBlockMaskGenerator3dConfig, Tag(MaskingType.InverseBlockMasking3d)]
    | Annotated[RandomMaskingGenerator2dConfig, Tag(MaskingType.RandomMasking2d)]
    | Annotated[RandomMaskingGenerator3dConfig, Tag(MaskingType.RandomMasking3d)],
    Discriminator("name"),
]
