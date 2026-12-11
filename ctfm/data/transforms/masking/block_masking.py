# Copyright (c) Meta Platforms, Inc. and affiliates.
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

import math
import random

import torch
from typing_extensions import override

from ctfm.data.transforms.masking.masking import MaskGenerator


class BlockMaskGeneratorBase(MaskGenerator):
    """Base class for block-based mask generators.

    Args:
        cyclic_shift: Whether to cyclically shift the block mask randomly along its axes.
    """

    def __init__(
        self,
        cyclic_shift: bool = False,
    ) -> None:
        self._cyclic_shift = cyclic_shift

    @override
    def generate(self, num_patches: int, input_size: int | tuple[int, ...]) -> torch.Tensor:
        raise NotImplementedError("Masking method not implemented.")


class BlockMaskGenerator2d(BlockMaskGeneratorBase):
    """Generates a contiguous block mask on a 2D grid with exactly ``num_patches`` masked.

    Block masking strategy adapted from:
    https://github.com/facebookresearch/capi/blob/65d549b004165a65b6f0ab3bf9551428e7b02023/data.py

    Args:
        cyclic_shift: Whether to cyclically shift the block randomly along both axes.
        aspect_ratio_range: Range ``(min, max)`` for sampling the height-to-width aspect ratio.
    """

    def __init__(
        self,
        cyclic_shift: bool = False,
        aspect_ratio_range: tuple[float, float] = (3 / 4, 4 / 3),
    ) -> None:
        super().__init__(cyclic_shift)
        self._log_aspect_ratio_range = tuple(math.log(r) for r in aspect_ratio_range)

    @override
    def generate(self, num_patches: int, input_size: int | tuple[int, ...]) -> torch.Tensor:
        """Generate a 2D block mask with exactly ``num_patches`` masked positions.

        Args:
            num_patches: Exact number of patches to mask.
            input_size: Patch grid dimensions as ``int`` (square) or ``(height, width)``.

        Returns:
            Boolean tensor of shape ``(height, width)``.

        Raises:
            ValueError: If ``num_patches`` exceeds the total grid size.
        """
        if isinstance(input_size, int):
            input_height = input_width = input_size
        else:
            input_height, input_width = input_size[0], input_size[1]

        if num_patches == 0:
            return torch.zeros(input_height, input_width, dtype=torch.bool)

        total = input_height * input_width
        if num_patches > total:
            raise ValueError(
                f"More mask patches '{num_patches}' requested than possible with input_size: '{input_size}'"
            )

        minimum_aspect_ratio = max(self._log_aspect_ratio_range[0], math.log(num_patches / input_width**2))
        maximum_aspect_ratio = min(self._log_aspect_ratio_range[1], math.log(input_height**2 / num_patches))
        aspect_ratio = math.exp(random.uniform(minimum_aspect_ratio, maximum_aspect_ratio))

        height = int(math.ceil(math.sqrt(num_patches * aspect_ratio)))
        width = int(math.ceil(math.sqrt(num_patches / aspect_ratio)))

        top = random.randint(0, input_height - height)
        left = random.randint(0, input_width - width)
        mask = torch.zeros(input_height, input_width, dtype=torch.bool)
        mask[top : top + height, left : left + width] = True

        mask = torch.flatten(mask)
        ids = torch.where(mask)[0][num_patches:]
        mask[ids] = False
        mask = mask.reshape(input_height, input_width)
        if self._cyclic_shift:
            shift_x = random.randint(0, mask.shape[0] - 1)
            shift_y = random.randint(0, mask.shape[1] - 1)
            mask = torch.roll(mask, (shift_x, shift_y), (0, 1))
        return mask


class BlockMaskGenerator3d(BlockMaskGeneratorBase):
    """Generates a contiguous block mask on a 3D grid with exactly ``num_patches`` masked.

    Block masking strategy adapted from:
    https://github.com/facebookresearch/capi/blob/65d549b004165a65b6f0ab3bf9551428e7b02023/data.py

    Args:
        cyclic_shift: Whether to cyclically shift the block randomly along all three axes.
        aspect_ratio_range_hw: Range ``(min, max)`` for sampling the height-to-width aspect ratio.
        area_bias: Parameters ``(alpha, beta)`` of a Beta distribution controlling the
            area-to-depth tradeoff. Increasing beta biases towards smaller areas and more depth.
    """

    def __init__(
        self,
        cyclic_shift: bool = False,
        aspect_ratio_range_hw: tuple[float, float] = (3 / 4, 4 / 3),
        area_bias: tuple[float, float] = (1.0, 1.0),
    ) -> None:
        super().__init__(cyclic_shift)
        self._log_aspect_ratio_range_hw = tuple(math.log(r) for r in aspect_ratio_range_hw)
        self._beta_dist = torch.distributions.Beta(area_bias[0], area_bias[1])

    @override
    def generate(self, num_patches: int, input_size: int | tuple[int, ...]) -> torch.Tensor:
        """Generate a 3D block mask with exactly ``num_patches`` masked positions.

        Args:
            num_patches: Exact number of patches to mask.
            input_size: Patch grid dimensions as ``int`` (cube) or ``(depth, height, width)``.

        Returns:
            Boolean tensor of shape ``(depth, height, width)``.

        Raises:
            ValueError: If ``num_patches`` exceeds the total grid size.
        """
        if isinstance(input_size, int):
            input_depth = input_height = input_width = input_size
        else:
            input_depth, input_height, input_width = input_size[0], input_size[1], input_size[2]

        if num_patches == 0:
            return torch.zeros(input_depth, input_height, input_width, dtype=torch.bool)

        total = input_depth * input_height * input_width
        if num_patches > total:
            raise ValueError(
                f"More mask patches '{num_patches}' requested than possible with input_size: '{input_size}'"
            )

        minimum_area = int(math.ceil(num_patches / input_depth))
        maximum_area = min(input_width * input_height, num_patches)
        area = int(math.ceil(minimum_area + self._beta_dist.sample().item() * (maximum_area - minimum_area)))

        minimum_aspect_ratio = max(self._log_aspect_ratio_range_hw[0], math.log(area / input_width**2))
        maximum_aspect_ratio = min(self._log_aspect_ratio_range_hw[1], math.log(input_height**2 / area))
        aspect_ratio = math.exp(random.uniform(minimum_aspect_ratio, maximum_aspect_ratio))

        height = int(math.ceil(math.sqrt(area * aspect_ratio)))
        width = int(math.ceil(math.sqrt(area / aspect_ratio)))
        depth = int(math.ceil(num_patches / area))

        top = random.randint(0, input_height - height)
        left = random.randint(0, input_width - width)
        front = random.randint(0, input_depth - depth)
        mask = torch.zeros(input_depth, input_height, input_width, dtype=torch.bool)
        mask[front : front + depth, top : top + height, left : left + width] = True

        perm_order = torch.randperm(3)
        mask_permuted = mask.permute(perm_order.tolist())
        mask_flat = torch.flatten(mask_permuted)
        ids = torch.where(mask_flat)[0][num_patches:]
        mask_flat[ids] = False
        mask_reshaped = mask_flat.reshape(mask_permuted.shape)
        inverse_perm = torch.argsort(perm_order)
        mask = mask_reshaped.permute(inverse_perm.tolist())
        if self._cyclic_shift:
            shift_z = random.randint(0, mask.shape[0] - 1)
            shift_x = random.randint(0, mask.shape[1] - 1)
            shift_y = random.randint(0, mask.shape[2] - 1)
            mask = torch.roll(mask, (shift_z, shift_x, shift_y), (0, 1, 2))
        return mask


class InverseBlockMaskGenerator2d(BlockMaskGenerator2d):
    """Generates an inverse block mask on a 2D grid.

    Generates a block mask of ``H*W - num_patches`` and inverts it, so that the
    *complement* of a contiguous block is masked instead.
    """

    @override
    def generate(self, num_patches: int, input_size: int | tuple[int, ...]) -> torch.Tensor:
        """Generate an inverse 2D block mask.

        Args:
            num_patches: Number of patches to mask (after inversion).
            input_size: Patch grid dimensions as ``int`` (square) or ``(height, width)``.

        Returns:
            Boolean tensor of shape ``(height, width)``.
        """
        if isinstance(input_size, int):
            total = input_size * input_size
        else:
            total = input_size[0] * input_size[1]
        return ~super().generate(total - num_patches, input_size)


class InverseBlockMaskGenerator3d(BlockMaskGenerator3d):
    """Generates an inverse block mask on a 3D grid.

    Generates a block mask of ``D*H*W - num_patches`` and inverts it, so that the
    *complement* of a contiguous block is masked instead.
    """

    @override
    def generate(self, num_patches: int, input_size: int | tuple[int, ...]) -> torch.Tensor:
        """Generate an inverse 3D block mask.

        Args:
            num_patches: Number of patches to mask (after inversion).
            input_size: Patch grid dimensions as ``int`` (cube) or ``(depth, height, width)``.

        Returns:
            Boolean tensor of shape ``(depth, height, width)``.
        """
        if isinstance(input_size, int):
            total = input_size * input_size * input_size
        else:
            total = input_size[0] * input_size[1] * input_size[2]
        return ~super().generate(total - num_patches, input_size)
