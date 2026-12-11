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
from abc import ABC, abstractmethod

import torch


class MaskGenerator(ABC):
    """Abstract base class for mask generators.

    Generators are pure strategy objects: all spatial parameters (grid size, etc.)
    are passed at call time via :meth:`generate`, not at construction.
    """

    def __init__(self) -> None:
        """Inits :class:`MaskGenerator`."""
        super().__init__()

    @abstractmethod
    def generate(self, num_patches: int, input_size: int | tuple[int, ...]) -> torch.Tensor:
        """Generate a mask tensor.

        Args:
            num_patches: Number of patches to mask.
            input_size: Patch grid dimensions. Can be a single integer for uniform grids
                or a tuple specifying each dimension.

        Returns:
            Boolean mask tensor of shape determined by ``input_size``.
        """
        raise NotImplementedError("Masking method not implemented.")
