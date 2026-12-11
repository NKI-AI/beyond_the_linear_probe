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
from abc import abstractmethod

import torch
from typing_extensions import override

from ctfm.data.transforms.masking.masking import MaskGenerator


class RandomMaskingGeneratorBase(MaskGenerator):
    """Abstract base class for generating random block masks for vision transformer patches.

    Creates boolean masks for images / patchified images, allowing for rectangular or square
    masked regions with configurable sizes and aspect ratios. The aspect ratios are
    log-transformed for uniform sampling between the minimum and maximum values.

    This is a pure strategy object: spatial parameters (``input_size``) are passed to
    :meth:`generate` at call time, not at construction.

    Args:
        min_num_patches: Minimum number of patches to mask in a single mask region.
        min_aspect_height_width: Minimum aspect ratio (height/width) for the masked regions.
            Values < 1 allow wider-than-tall rectangles.
        max_aspect_height_width: Maximum aspect ratio (height/width) for the masked regions.
            If ``None``, set to the reciprocal of ``min_aspect_height_width``.
    """

    def __init__(
        self,
        min_num_patches: int,
        min_aspect_height_width: float = 0.3,
        max_aspect_height_width: float | None = None,
    ) -> None:
        self._min_num_patches = min_num_patches
        self._min_aspect_height_width = min_aspect_height_width
        self._max_aspect_height_width: float = (
            max_aspect_height_width if max_aspect_height_width is not None else 1 / min_aspect_height_width
        )

        self._log_aspect_ratio_height_width = (
            math.log(self._min_aspect_height_width),
            math.log(self._max_aspect_height_width),
        )

    @abstractmethod
    def _get_shape(self, input_size: int | tuple[int, ...]) -> tuple[int, ...]:
        """Return the mask shape from the given input size.

        Args:
            input_size: Grid size as a scalar (uniform) or tuple.

        Returns:
            Shape tuple. For 2D: ``(height, width)``. For 3D: ``(depth, height, width)``.
        """

    @abstractmethod
    def _mask(self, mask: torch.Tensor, max_mask_patches: int) -> int:
        """Apply a single masking block to the input tensor in-place.

        Subclasses derive grid dimensions from ``mask.shape``.

        Args:
            mask: Boolean tensor to be modified with new masked regions.
            max_mask_patches: Maximum number of patches that can be masked in this call.

        Returns:
            Number of patches that were actually masked.
        """

    @override
    def generate(self, num_patches: int, input_size: int | tuple[int, ...]) -> torch.Tensor:
        """Generate a mask with the specified number of masked patches.

        Args:
            num_patches: Target number of patches to mask.
            input_size: Patch grid dimensions.

        Returns:
            Boolean tensor with approximately ``num_patches`` masked patches.
        """
        shape = self._get_shape(input_size)
        mask = torch.zeros(list(shape), dtype=torch.bool)
        max_num_patches = math.prod(shape)
        mask_count = 0
        while mask_count < num_patches:
            current_max_mask_patches = num_patches - mask_count
            current_max_mask_patches = min(current_max_mask_patches, max_num_patches)

            delta = self._mask(mask, current_max_mask_patches)
            if delta == 0:
                break
            else:
                mask_count += delta

        return mask


class RandomMaskingGenerator2d(RandomMaskingGeneratorBase):
    """Generates random block masks for a 2D image grid / patchified grid.

    Iteratively places rectangular masked blocks with random positions and aspect ratios
    until the target number of masked patches is reached.

    Args:
        min_num_patches: Minimum number of patches to mask in a single mask region.
        min_aspect_height_width: Minimum aspect ratio (height/width) for the masked regions.
            Values < 1 allow wider-than-tall rectangles.
        max_aspect_height_width: Maximum aspect ratio (height/width) for the masked regions.
            If ``None``, set to the reciprocal of ``min_aspect_height_width``.
    """

    _RETRY_RANGE = 10

    @override
    def _get_shape(self, input_size: int | tuple[int, ...]) -> tuple[int, int]:
        if isinstance(input_size, tuple):
            return (input_size[0], input_size[1])
        return (input_size, input_size)

    @override
    def _mask(self, mask: torch.Tensor, max_mask_patches: int) -> int:
        """Apply a 2D rectangular masking block to the input tensor.

        Masking algorithm adapted from the DINOv2 reference implementation:
        https://github.com/facebookresearch/dinov2/blob/main/dinov2/data/masking.py

        Args:
            mask: Boolean tensor to be modified with new masked regions.
            max_mask_patches: Maximum number of patches that can be masked in this call.

        Returns:
            Number of patches that were actually masked.
        """
        input_height, input_width = mask.shape[0], mask.shape[1]
        delta: int = 0
        for _ in range(self._RETRY_RANGE):
            # NOTE: max_mask_patches can become smaller than self._min_num_patches because it is
            # decremented in generate(). This matches the original DINOv2 behavior.
            target_area = random.uniform(self._min_num_patches, max_mask_patches)
            aspect_ratio = math.exp(random.uniform(*self._log_aspect_ratio_height_width))
            mask_height = int(round(math.sqrt(target_area * aspect_ratio)))
            mask_width = int(round(math.sqrt(target_area / aspect_ratio)))
            if mask_width < input_width and mask_height < input_height:
                top = random.randint(0, input_height - mask_height)
                left = random.randint(0, input_width - mask_width)

                num_masked = mask[top : top + mask_height, left : left + mask_width].sum()
                if 0 < mask_height * mask_width - num_masked <= max_mask_patches:
                    mask_region = mask[top : top + mask_height, left : left + mask_width]
                    zero_positions = mask_region == 0
                    delta = int(zero_positions.sum().item())
                    mask_region[zero_positions] = True

                if delta > 0:
                    break
        return delta


class RandomMaskingGenerator3d(RandomMaskingGeneratorBase):
    """Generates random block masks for a 3D volume / patchified volume.

    Extends the 2D masking strategy with an additional depth dimension, creating cuboid
    masked regions with configurable aspect ratios for height/width and height/depth.

    Args:
        min_num_patches: Minimum number of patches to mask in a single mask region.
        min_aspect_height_width: Minimum aspect ratio (height/width) for the masked regions.
            Values < 1 allow wider-than-tall rectangles.
        max_aspect_height_width: Maximum aspect ratio (height/width) for the masked regions.
            If ``None``, set to the reciprocal of ``min_aspect_height_width``.
        min_aspect_height_depth: Minimum aspect ratio (height/depth) for the masked regions.
        max_aspect_height_depth: Maximum aspect ratio (height/depth) for the masked regions.
            If ``None``, set to the reciprocal of ``min_aspect_height_depth``.
    """

    _RETRY_RANGE = 10

    def __init__(
        self,
        min_num_patches: int,
        min_aspect_height_width: float = 0.3,
        max_aspect_height_width: float | None = None,
        min_aspect_height_depth: float = 0.3,
        max_aspect_height_depth: float | None = 0.4,
    ) -> None:
        super().__init__(min_num_patches, min_aspect_height_width, max_aspect_height_width)

        self._min_aspect_height_depth = min_aspect_height_depth
        self._max_aspect_height_depth: float = (
            max_aspect_height_depth if max_aspect_height_depth is not None else 1 / min_aspect_height_depth
        )

        self._log_aspect_ratio_height_depth = (
            math.log(self._min_aspect_height_depth),
            math.log(self._max_aspect_height_depth),
        )

    @override
    def _get_shape(self, input_size: int | tuple[int, ...]) -> tuple[int, int, int]:
        if isinstance(input_size, tuple):
            return (input_size[0], input_size[1], input_size[2])
        return (input_size, input_size, input_size)

    @override
    def _mask(self, mask: torch.Tensor, max_mask_patches: int) -> int:
        """Apply a 3D cuboid masking block to the input tensor.

        Args:
            mask: Boolean tensor to be modified with new masked regions.
            max_mask_patches: Maximum number of patches that can be masked in this call.

        Returns:
            Number of patches that were actually masked.
        """
        input_depth, input_height, input_width = mask.shape[0], mask.shape[1], mask.shape[2]
        delta: int = 0
        for _ in range(self._RETRY_RANGE):
            # NOTE: max_mask_patches can become smaller than self._min_num_patches because it is
            # decremented in generate(). This matches the original DINOv2 behavior.
            target_volume = random.uniform(self._min_num_patches, max_mask_patches)
            aspect_ratio_hw = math.exp(random.uniform(*self._log_aspect_ratio_height_width))
            aspect_ratio_hd = math.exp(random.uniform(*self._log_aspect_ratio_height_depth))

            mask_height = int(round((target_volume / (aspect_ratio_hd * aspect_ratio_hw)) ** (1 / 3)))
            mask_depth = int(round(aspect_ratio_hd * mask_height))
            mask_width = int(round(aspect_ratio_hw * mask_height))

            # depth dimension may be small enough that the entire depth can be covered
            if mask_width < input_width and mask_height < input_height and 0 < mask_depth <= input_depth:
                front = random.randint(0, input_depth - mask_depth)
                top = random.randint(0, input_height - mask_height)
                left = random.randint(0, input_width - mask_width)

                num_masked = mask[front : front + mask_depth, top : top + mask_height, left : left + mask_width].sum()

                if 0 < mask_height * mask_width * mask_depth - num_masked <= max_mask_patches:
                    mask_region = mask[front : front + mask_depth, top : top + mask_height, left : left + mask_width]
                    zero_positions = mask_region == 0
                    delta = int(zero_positions.sum().item())
                    mask_region[zero_positions] = True

                if delta > 0:
                    break

        return delta
