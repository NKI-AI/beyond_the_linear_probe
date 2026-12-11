"""Spatial transforms for the CTFM framework."""

import random
from typing import Any

import torch
from typing_extensions import override

from ctfm.data.transforms.base import CTFMTransform
from ctfm.data.transforms.dim import DimSpec
from ctfm.data.transforms.functionals.spatial import (
    flatten_to_dims,
    random_resized_crop_2d3d,
    sample_2d_crop_boxes,
    unflatten_from_dims,
)
from ctfm.data.transforms.masking import MaskGenerator
from ctfm.type_aliases import TensorOrAnyDict
from ctfm.utils.random import py_temp_seed

__all__ = [
    "ChannelDuplicator",
    "iBOTPatchMasks",
    "MultiCrop",
    "RandomFlip3D",
    "RandomResizedCrop",
    "RandomRot90_3D",
    "RandomZoom3D",
]


class ChannelDuplicator(CTFMTransform):
    """Duplicate channels of a tensor to a target number of channels.

    If the number of channels is already the target number of channels, the transform is a no-op.

    If the number of channels is not divisible by the target number of channels, the transform will repeat the channels
    and stop when the number of channels is the target number of channels.

    If the number of channels is 1, the transform will duplicate the channel to the target number of channels.

    If the number of channels is greater than the target number of channels, the transform will raise an error.

    Args:
        keys: Key or keys to apply the transform to. If a list, the transform will be applied to each key.
        num_channels: Target number of channels to duplicate to.
        dim: The dimension specification for this transform. Default is :obj:`None`.
            Can be set later with the :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
            If :obj:`None`, the dimension specification will need to be set later with the
            :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
    """

    def __init__(self, keys: str | list[str] | tuple[str, ...], num_channels: int, dim: DimSpec | None = None) -> None:
        """Inits :class:`ChannelDuplicator`.

        Args:
            keys: Key or keys to apply the transform to. If a list, the transform will be applied to each key.
            num_channels: Target number of channels to duplicate to.
            dim: The dimension specification for this transform. Default is :obj:`None`.
                Can be set later with the :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
                If :obj:`None`, the dimension specification will need to be set later with the
                :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
        """
        super().__init__(keys=keys, dim=dim)
        self.num_channels = num_channels

    def _transform(self, sample: TensorOrAnyDict) -> TensorOrAnyDict:
        """Transform pass of :class:`ChannelDuplicator`.

        Args:
            sample: The sample containing the keys to apply the channel duplicator to.

        Returns:
            The sample with the channel duplicator applied to the keys.
        """
        for key in self.keys:
            x = sample[key]
            if self.channels_dim is None:
                raise ValueError(f"{self.transform_name}: channels_dim is None but required.")
            channels_dim = self.channels_dim
            current_channels = x.shape[channels_dim]

            if current_channels == self.num_channels:
                continue

            if current_channels > self.num_channels:
                raise ValueError(
                    f"ChannelDuplicator cannot reduce channels from {current_channels} to {self.num_channels}. "
                    f"Use a different transform to reduce channels."
                )

            reps = [1] * x.dim()
            reps[channels_dim] = self.num_channels // current_channels + (
                1 if self.num_channels % current_channels != 0 else 0
            )
            repeated_x = x.repeat(*reps)
            indices = torch.arange(self.num_channels, device=x.device, dtype=torch.long)
            sample[key] = repeated_x.index_select(channels_dim, indices)
        return sample


class RecordSpatialSizes(CTFMTransform):
    """Attach `<key>_spatial_sizes` tensors recording true spatial dimensions."""

    def __init__(self, keys: str | list[str] | tuple[str, ...], dim: DimSpec | None = None) -> None:
        """Inits :class:`RecordSpatialSizes`.

        Args:
            keys: Key or keys to apply the transform to. If a list, the transform will be applied to each key.
            dim: The dimension specification for this transform. Default is :obj:`None`.
                Can be set later with the :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
                If :obj:`None`, the dimension specification will need to be set later with the
                :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
        """
        super().__init__(keys=keys, dim=dim)

    def _transform(self, sample: TensorOrAnyDict) -> TensorOrAnyDict:
        """Transform pass of :class:`RecordSpatialSizes`.

        Args:
            sample: The sample containing the keys to apply the record spatial sizes to.

        Returns:
            The sample with the record spatial sizes applied to the keys.
        """
        for key in self.keys:
            tensor = sample[key]
            B = tensor.shape[0]
            spatial_shape = tensor.shape[-self.spatial_ndims :]
            sizes = torch.tensor(spatial_shape, dtype=torch.long, device=tensor.device).unsqueeze(0).repeat(B, 1)
            sample[f"{key}_spatial_sizes"] = sizes
        return sample


class RandomResizedCrop(CTFMTransform):
    r"""Random resized crop performed batch-wise over H and W (with optional contiguous depth sub-sampling).

    This transform always crops/resizes in the last two spatial dimensions (``H``, ``W``).
    For 3D inputs, the depth dimension (``D``) is not geometrically rescaled; instead, if ``size`` requests
    fewer slices than available (``D_out < D``), a *contiguous* block of ``D_out`` slices is sampled per item.

    Accepted input ranks (batched):
        - 2D: ``(B, C, H, W)`` (no depth)
        - 3D: ``(B, C, D, H, W)``

    Args:
        keys: Key or keys to apply the transform to.
        size: Output size of the random resized crops:
            - 2D inputs: ``(H_out, W_out)``
            - 3D inputs: ``(D_out, H_out, W_out)`` or ``(H_out, W_out)`` (the latter keeps ``D_out = D``)
        scale: Sampled area scale (for the 2D crop region in HxW), as a tuple ``(min, max)`` in ``(0, 1]``.
        ratio: Sampled aspect ratio (W/H) for the 2D crop region, e.g. ``(3/4, 4/3)``.
        align_corners: Passed through to bilinear interpolation for resizing in :math:`H \times W`.
        dim: The dimension specification for this transform. Default is :obj:`None`.
            Can be set later with the :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
            If :obj:`None`, the dimension specification will need to be set later with the
            :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
        seed: Optional seed for random operations. Can be:
            - :obj:`None`: Use the default rng state (fully random)
            - :obj:`int`: Use a fixed seed for all samples (reproducible)
            - :obj:`"filename"`: Derive seed from filename fetched from sample dict (e.g., ``sample["filename"]``)
            Default is :obj:`None`.
        filename_key: The key in the sample dict to fetch the filename from. Only used when ``seed="filename"``.
            For batched samples, the value can be a single string or a list/tuple of strings (will use first).
            Default is :obj:`"filename"`.

    Note:
        - Required auxiliary field per key: ``f"{key}_spatial_sizes"`` of type :obj:`torch.Tensor` of shape
          ``(N, spatial_ndims)``, where the last two entries are ``(H, W)``.
          If 3D, the last three entries are ``(D, H, W)``. Values must reflect the unpadded spatial sizes of each item.
        - Only :math:`H` and :math:`W` are cropped/rescaled. :math:`D` is optionally sub-sampled as a contiguous block
          (no interpolation in :math:`D`).
        - Behavior and randomness are per-item in the batch.

    """

    def __init__(
        self,
        keys: str | list[str] | tuple[str, ...],
        size: tuple[int, int] | tuple[int, int, int],
        scale: tuple[float, float] = (0.08, 1.0),
        ratio: tuple[float, float] = (3 / 4, 4 / 3),
        align_corners: bool = False,
        dim: DimSpec | None = None,
        seed: int | str | None = None,
        filename_key: str = "filename",
    ) -> None:
        """Inits :class:`RandomResizedCrop`.

        Args:
            keys: Key or keys to apply the transform to.
            size: Output size of the random resized crops:
                - 2D inputs: ``(H_out, W_out)``
                - 3D inputs: ``(D_out, H_out, W_out)`` or ``(H_out, W_out)`` (the latter keeps ``D_out = D``)
            scale: Sampled area scale (for the 2D crop region in HxW), as a tuple ``(min, max)`` in ``(0, 1]``.
            ratio: Sampled aspect ratio (W/H) for the 2D crop region, e.g. ``(3/4, 4/3)``.
            align_corners: Passed through to bilinear interpolation for resizing in :math:`H \times W`.
            dim: The dimension specification for this transform. Default is :obj:`None`.
                Can be set later with the :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
                If :obj:`None`, the dimension specification will need to be set later with the
                :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
            seed: Optional seed for random operations. Can be:
                - :obj:`None`: Use the default rng state (fully random)
                - :obj:`int`: Use a fixed seed for all samples (reproducible)
                - :obj:`"filename"`: Derive seed from filename fetched from sample dict (e.g., ``sample["filename"]``)
                Default is :obj:`None`.
            filename_key: The key in the sample dict to fetch the filename from. Only used when ``seed="filename"``.
                For batched samples, the value can be a single string or a list/tuple of strings (will use first).
                Default is :obj:`"filename"`.
        """
        super().__init__(keys=keys, dim=dim, seed=seed, filename_key=filename_key)
        self.size = size
        self.scale = scale
        self.ratio = ratio
        self.align_corners = align_corners
        self.spatial_sizes_keys = (
            [f"{key}_spatial_sizes" for key in keys] if isinstance(keys, (list, tuple)) else [f"{keys}_spatial_sizes"]
        )

    def _require_spatial_sizes(self, sample: TensorOrAnyDict, key: str, batch_size: int) -> torch.Tensor:
        """Require the spatial sizes of the sample.
        Args:
            sample: The sample to require the spatial sizes from.
            key: The key of the sample to require the spatial sizes from.
            batch_size: The batch size of the sample.

        Returns:
            The spatial sizes of the sample.
        """
        spatial_sizes_key = f"{key}_spatial_sizes"
        if spatial_sizes_key not in sample:
            raise ValueError(
                f"{self.transform_name}: expected auxiliary key '{spatial_sizes_key}' in the sample. "
                "If you run device-side transforms, use AcceleratedDataLoader with ListCollateFn."
            )
        spatial_sizes = sample[spatial_sizes_key]
        if not torch.is_tensor(spatial_sizes):
            raise TypeError(
                f"{self.transform_name}: '{spatial_sizes_key}' must be a torch.Tensor, got {type(spatial_sizes)}."
            )
        if spatial_sizes.ndim != 2 or spatial_sizes.shape[0] != batch_size:
            raise ValueError(
                f"{self.transform_name}: '{spatial_sizes_key}' must have shape (N, spatial_ndims); "
                f"got {tuple(spatial_sizes.shape)}, expected N={batch_size}."
            )
        return spatial_sizes

    def _transform(self, sample: TensorOrAnyDict) -> TensorOrAnyDict:
        """Transform pass of :class:`RandomResizedCrop`.

        Args:
            sample: The sample containing the keys to apply the random resized crop to, as well as the auxiliary key
                containing the spatial sizes of the corresponding keys.

        Returns:
            The sample with the random resized crop applied to the keys.
        """
        for key in self.keys:
            data = sample[key]
            self._validate_batched_rank(data)

            B = data.shape[0]
            device = data.device
            spatial_sizes = self._require_spatial_sizes(sample, key, B)

            # Flatten all non-(C, spatial) leading dims into batch so we can operate on 2D/3D uniformly.
            # If input is (B, C, H, W) -> preserve last 2; if (B, C, D, H, W) -> preserve last 3.
            data_flat, lead_shape = flatten_to_dims(data, 2 if data.ndim == 4 else 3)

            # Heights and widths correspond to the last two spatial dims for each item.
            heights = spatial_sizes[:, -2].to(device)
            widths = spatial_sizes[:, -1].to(device)

            # If we introduced extra leading items via flattening (e.g., extra spatial dims),
            # tile H/W so each flattened item has a corresponding size.
            N_flat = data_flat.shape[0]
            if heights.shape[0] != N_flat:
                if N_flat % heights.shape[0] != 0:
                    raise ValueError(
                        f"{self.transform_name}: cannot broadcast spatial sizes from length {heights.shape[0]} "
                        f"to {N_flat}."
                    )
                reps = N_flat // heights.shape[0]
                heights = heights.repeat_interleave(reps)
                widths = widths.repeat_interleave(reps)

            # Per-item 2D crop boxes in (x1, y1, x2, y2)
            crop_boxes = sample_2d_crop_boxes(
                batch_size=data_flat.shape[0],
                heights=heights,
                widths=widths,
                scale=self.scale,
                ratio=self.ratio,
                device=device,
                generator=self.rng,
            )

            # Apply crop + resize on (H, W); optionally sub-sample contiguous D block if requested by size.
            data_flat_cropped = random_resized_crop_2d3d(
                data=data_flat,
                crop_boxes=crop_boxes,
                output_size=self.size,
                align_corners=self.align_corners,
                generator=self.rng,
            )

            # Restore original leading dims
            sample[key] = unflatten_from_dims(x_flat=data_flat_cropped, lead_shape=lead_shape)

        return sample


class iBOTPatchMasks(CTFMTransform):
    r"""Mask generation for global crops (DINOv2 / iBOT-style).

    Produces boolean masks. Uses :mod:`ctfm.data.transforms.masking` for block-based mask generation with
    stratified mask-ratio scheduling and per-crop masking probability.
    """

    def __init__(
        self,
        keys: str | list[str] | tuple[str, ...],
        num_global_crops: int = 2,
        global_crops_size: tuple[int, int] | tuple[int, int, int] = (224, 224),
        patch_size: tuple[int, int] | tuple[int, int, int] = (16, 16),
        mask_ratio_min_max: tuple[float, float] = (0.1, 0.5),
        mask_sample_probability: float = 0.5,
        mask_generator: MaskGenerator | None = None,
        masks_key: str = "dinov2_masks",
        dim: DimSpec | None = None,
        seed: int | str | None = None,
        filename_key: str = "filename",
    ) -> None:
        super().__init__(keys=keys, dim=dim, seed=seed, filename_key=filename_key)
        if isinstance(keys, (list, tuple)):
            if len(keys) != 1:
                raise ValueError(f"{self.transform_name} supports exactly one key for batch size.")
            input_key = keys[0]
        else:
            input_key = keys
        self._input_key = input_key
        self._num_global_crops = num_global_crops
        self._global_crop_size = tuple(global_crops_size)
        self._patch_size = tuple(patch_size)
        self._mask_ratio_min_max = mask_ratio_min_max
        self._mask_sample_probability = mask_sample_probability
        self._mask_generator = mask_generator
        self._masks_key = masks_key
        self._validate_patch_size()

    @override
    @property
    def aux_keys(self) -> list[str]:
        """Mask keys are outputs, not required inputs."""
        return []

    def _validate_patch_size(self) -> None:
        for g, p in zip(self._global_crop_size[::-1], self._patch_size[::-1]):
            if g % p != 0:
                raise ValueError(
                    f"Global crop size {self._global_crop_size} is not divisible by patch size {self._patch_size}."
                )

    @staticmethod
    def _patch_grid_and_count(
        global_crops_size: tuple[int, ...], patch_size: tuple[int, ...]
    ) -> tuple[tuple[int, ...], int]:
        g_len, p_len = len(global_crops_size), len(patch_size)
        if g_len <= p_len:
            # Allow 2D crop with 3D patch (e.g. 2D crop from volume): pad crop with leading dims from patch.
            if g_len < p_len:
                global_crops_size = patch_size[: p_len - g_len] + tuple(global_crops_size)
        else:
            # Pad patch_size with leading 1s so grid length matches global_crops_size.
            patch_size = (1,) * (g_len - p_len) + tuple(patch_size)
        grid = tuple(c // p for c, p in zip(global_crops_size, patch_size, strict=True))
        n_patches = 1
        for d in grid:
            n_patches *= d
        return grid, n_patches

    def _transform(self, sample: TensorOrAnyDict) -> TensorOrAnyDict:
        if self._mask_generator is None or self._mask_ratio_min_max[1] <= 0:
            return sample

        if self._input_key not in sample:
            raise KeyError(f"{self.transform_name} expects '{self._input_key}' in the batch.")

        data = sample[self._input_key]
        batch_size = data.shape[0]

        patch_grid, n_patches = self._patch_grid_and_count(self._global_crop_size, self._patch_size)
        num_global_crops = self._num_global_crops
        b_total = batch_size * num_global_crops

        p = self._mask_sample_probability
        ratio_min, ratio_max = self._mask_ratio_min_max

        probs = torch.rand(b_total, generator=self.rng, device=data.device)
        ratios = ratio_min + (ratio_max - ratio_min) * torch.rand(b_total, generator=self.rng, device=data.device)

        masks_list: list[torch.Tensor] = []
        # TODO: Make mask generator compatible with PyTorch
        with py_temp_seed(int(torch.randint(0, 2**31, (1,), generator=self.rng, device=data.device).item())):
            for i in range(b_total):
                if probs[i].item() < p:
                    num_masking = int(n_patches * ratios[i].item())
                    masks_list.append(self._mask_generator.generate(num_masking, patch_grid))
                else:
                    masks_list.append(self._mask_generator.generate(0, patch_grid))

        collated_flat = torch.stack(masks_list).flatten(1)
        masks = collated_flat.view(batch_size, num_global_crops, n_patches).to(data.device, non_blocking=True)

        sample[self._masks_key] = masks
        return sample


class MultiCrop(CTFMTransform):
    r"""Multi-crop generation (global + local) inspired by DINOv2.

    For each input sample, this transform applies :class:`RandomResizedCrop` multiple times to produce:
        - num_global_crops global views with shape :math:`(C, H_g, W_g)`
        - num_local_crops local views with shape :math:`(C, H_l, W_l)`

    where :math:`(H_g, W_g)` = global_crops_size and :math:`(H_l, W_l)` = local_crops_size.

    The transform expects exactly one input tensor key and an auxiliary spatial sizes key
    ``<key>_spatial_sizes``. Output crops are stacked (batch-first) under
    :math:`\text{global_crops_key}` and :math:`\text{local_crops_key}`.
    For masking use :class:`iBOTPatchMasks` separately.
    """

    def __init__(
        self,
        keys: str | list[str] | tuple[str, ...],
        spatial_sizes_key: str | None = None,
        global_crops_key: str = "global_crops",
        local_crops_key: str | None = "local_crops",
        num_global_crops: int = 2,
        num_local_crops: int = 4,
        global_crops_size: tuple[int, int] | tuple[int, int, int] = (224, 224),
        local_crops_size: tuple[int, int] | tuple[int, int, int] = (96, 96),
        global_crops_scale: tuple[float, float] = (0.4, 1.0),
        local_crops_scale: tuple[float, float] = (0.05, 0.4),
        patch_size: tuple[int, int] | tuple[int, int, int] = (16, 16),
        dim: DimSpec | None = None,
        seed: int | str | None = None,
        filename_key: str = "filename",
    ) -> None:
        super().__init__(keys=keys, dim=None, seed=seed, filename_key=filename_key)
        if isinstance(keys, (list, tuple)):
            if len(keys) != 1:
                raise ValueError(f"{self.transform_name} supports exactly one tensor key.")
            input_key = keys[0]
        else:
            input_key = keys
        self._input_key = input_key
        self._spatial_sizes_key = spatial_sizes_key or f"{input_key}_spatial_sizes"
        self._global_crops_key = global_crops_key
        self._local_crops_key = local_crops_key

        self._num_global_crops = num_global_crops
        self._num_local_crops = num_local_crops

        self._global_crop_size = tuple(global_crops_size)
        self._local_crop_size = tuple(local_crops_size)
        self._global_crops_scale = global_crops_scale
        self._local_crops_scale = local_crops_scale

        self._patch_size = tuple(patch_size)
        self._validate_patch_size()

        self._global_transform = [
            RandomResizedCrop(
                keys=input_key,
                size=self._global_crop_size,
                scale=self._global_crops_scale,
                dim=dim,
                seed=seed,
                filename_key=filename_key,
            )
            for _ in range(self._num_global_crops)
        ]

        self._local_transform = (
            [
                RandomResizedCrop(
                    keys=input_key,
                    size=self._local_crop_size,
                    scale=self._local_crops_scale,
                    dim=dim,
                    seed=seed,
                    filename_key=filename_key,
                )
                for _ in range(self._num_local_crops)
            ]
            if self._num_local_crops > 0
            else None
        )

        if dim is not None:
            self.dim = dim

    def _validate_patch_size(self) -> None:
        """Validate the patch size against the global crop size.

        Raises:
            ValueError: If the global crop size is not divisible by the patch size.
        """
        for g, p in zip(self._global_crop_size[::-1], self._patch_size[::-1]):
            if g % p != 0:
                raise ValueError(
                    f"Global crop {self._global_crop_size} is not divisible by patch size {self._patch_size}."
                )

    @override
    @CTFMTransform.dim.setter
    def dim(self, dim: DimSpec) -> None:
        """Propagate dimension metadata to nested ``RandomResizedCrop`` transforms.

        Args:
            dim: Dimension specification inferred by the accelerated dataloader.
        """
        CTFMTransform.dim.fset(self, dim)
        if not hasattr(self, "_global_transform") or self._global_transform is None:
            return
        for t in self._global_transform:
            t.dim = dim
        if self._local_transform is not None:
            for t in self._local_transform:
                t.dim = dim

    def _transform(self, sample: TensorOrAnyDict) -> TensorOrAnyDict:
        """Forward pass of :class:`MultiCrop`.

        Args:
            sample: Batch dictionary containing ``self._input_key`` and the corresponding spatial sizes.

        Returns:
            Batch dictionary augmented with global/local crops.
        """
        if self._spatial_sizes_key not in sample:
            raise KeyError(
                f"{self.transform_name} expects '{self._spatial_sizes_key}' to be present in the batch. "
                "Ensure accelerated dataloaders provide spatial metadata."
                "If using at dataset level or using custom dataloader, ensure to set the spatial_sizes_key "
                "by using RecordSpatialSizes transform before this transform."
            )
        if self._input_key not in sample:
            raise KeyError(f"{self.transform_name} expects '{self._input_key}' to be present in the batch.")

        data = sample[self._input_key]  # (B, C, *spatial)
        spatial_sizes = sample[self._spatial_sizes_key]  # (B, spatial_ndims)

        global_crops = self._generate_crops(
            data, spatial_sizes, self._global_transform, sample
        )  # N_global x (B, C, *spatial)

        sample[self._global_crops_key] = torch.stack(
            global_crops, dim=1
        )  # Batch-first layout: (B, N_global, C, *spatial)

        if self._local_transform is not None and self._num_local_crops > 0:
            local_crops = self._generate_crops(
                data, spatial_sizes, self._local_transform, sample
            )  # N_local x (B, C, *spatial)
            # Batch-first layout: (B, N_local, C, ...)
            sample[self._local_crops_key or f"{self._input_key}_local_crops"] = torch.stack(
                local_crops, dim=1
            )  # (B, N_local, C, *spatial)
        elif self._local_crops_key is not None:
            sample[self._local_crops_key] = None

        return sample

    def _generate_crops(
        self,
        data: torch.Tensor,
        spatial_sizes: torch.Tensor,
        transform: list[RandomResizedCrop],
        sample: TensorOrAnyDict,
    ) -> list[torch.Tensor]:
        """Generate crops via a list of :class:`~ctfm.data.transforms.modules.spatial.RandomResizedCrop` transforms.

        Args:
            data: Batched tensor containing the original images.
            spatial_sizes: Tensor describing the unpadded spatial sizes of each item.
            transform: Crop transform to apply (global or local).
            sample: Original sample dict to propagate auxiliary fields.

        Returns:
            Crop tensors to be stacked along the crop dimension.
        """
        crops: list[torch.Tensor] = []
        for i, t in enumerate(transform):
            working_sample: dict[str, Any] = {
                self._input_key: data,
                self._spatial_sizes_key: spatial_sizes,
            }
            # Provide alias for transforms that expect <key>_spatial_sizes
            default_sizes_key = f"{self._input_key}_spatial_sizes"
            if self._spatial_sizes_key != default_sizes_key:
                working_sample[default_sizes_key] = spatial_sizes

            if self.seed == "filename" and self.filename_key in sample:
                working_sample[self.filename_key] = sample[self.filename_key]
            # Need to set the seed accordingly:
            # 1) ensure that crops are not the same when seed is fixed,
            # 2) ensure that crops are reproducible when seed is set (either int or "filename")
            if self.seed is not None:
                if self.seed == "filename":
                    working_sample[self.filename_key] = f"{self.filename_key}_{i}"
                else:
                    t.seed = torch.randint(0, 1000000, (1,), generator=self.rng).item() + i
            cropped = t(working_sample)
            crops.append(cropped[self._input_key])
        return crops

    @override
    @property
    def aux_keys(self) -> list[str]:
        """Expose auxiliary keys consumed by this transform.

        Returns:
            Keys that must be present in the batch before this transform executes.
        """
        return [self._spatial_sizes_key]

    @CTFMTransform.device.setter
    def device(self, device: torch.device) -> None:
        """Set the device for this transform.

        Also set the device for the :class:`~ctfm.data.transforms.modules.spatial.RandomResizedCrop` transforms.

        Args:
            device: The device for this transform.
        """
        CTFMTransform.device.fset(self, device)

        # Move each global/local transform to the device of the data
        for t in self._global_transform:
            t.device = device
        if self._local_transform is not None:
            for t in self._local_transform:
                t.device = device


# ============================================================================
# 3D volumetric spatial augmentations
# Designed for multi-key use: spatial parameters are sampled ONCE and applied
# identically to every listed key, so data (1,D,H,W) and fg_mask (K,D,H,W)
# always receive the same geometric transformation.
# ============================================================================

import torch.nn.functional as F  # noqa: E402


class RandomFlip3D(CTFMTransform):
    """Randomly flip a 3-D volume along any subset of its spatial axes.

    Each spatial axis (D, H, W) is flipped independently with probability
    ``axis_prob``.  The outer ``prob`` controls whether the transform is
    applied at all for a given sample.

    All keys receive the **same** flip decision — passing both ``data`` and
    ``fg_mask`` guarantees spatial consistency.

    Parameters
    ----------
    keys:
        Keys to transform (e.g. ``["data", "fg_mask"]``).
    prob:
        Probability of applying any flip. Default ``0.5``.
    axis_prob:
        Per-axis probability of flipping once the transform is triggered.
        Default ``0.5`` (each axis flipped independently).
    axes:
        Which spatial axes may be flipped, as indices into ``(D, H, W)``
        (``0``=D, ``1``=H, ``2``=W). Default ``None`` = all three. For CT in
        ``(z, y, x)`` layout, ``[2]`` restricts flips to left–right, which keeps
        cranio-caudal / antero-posterior anatomy (and level labels) intact.
    """

    def __init__(
        self,
        keys: str | list[str] | tuple[str, ...],
        prob: float = 0.5,
        axis_prob: float = 0.5,
        axes: list[int] | tuple[int, ...] | None = None,
        dim: DimSpec | None = None,
        seed: int | str | None = None,
        filename_key: str = "filename",
    ) -> None:
        super().__init__(keys=keys, dim=dim, seed=seed, filename_key=filename_key)
        self.prob = float(prob)
        self.axis_prob = float(axis_prob)
        self.axes: list[int] | None = None if axes is None else [int(a) for a in axes]
        if self.axes is not None and any(a < 0 or a > 2 for a in self.axes):
            raise ValueError(f"RandomFlip3D axes must be in {{0, 1, 2}}, got {self.axes}")

    def _transform(self, sample: TensorOrAnyDict) -> TensorOrAnyDict:
        # Sample overall trigger once
        if torch.rand(1, generator=self.rng).item() >= self.prob:
            return sample

        # spatial_dims comes from DimSpec set by attach_dim_to_transforms
        # e.g. for (B, C, D, H, W): spatial_dims = (2, 3, 4)
        candidates = list(self.spatial_dims)
        if self.axes is not None:
            candidates = [candidates[a] for a in self.axes]
        flip_dims = [d for d in candidates if torch.rand(1, generator=self.rng).item() < self.axis_prob]
        if not flip_dims:
            return sample

        for key in self.keys:
            if key not in sample:
                continue
            sample[key] = torch.flip(sample[key], dims=flip_dims)

        return sample


class RandomRot90_3D(CTFMTransform):
    """Randomly rotate a 3-D volume by multiples of 90° in a random spatial plane.

    A spatial plane (pair of axes from D/H/W) is chosen uniformly at random,
    and the volume is rotated by ``k ∈ {1, 2, 3}`` quarter-turns.  The same
    plane and ``k`` are applied to every listed key.

    Parameters
    ----------
    keys:
        Keys to transform (e.g. ``["data", "fg_mask"]``).
    prob:
        Probability of applying the transform. Default ``0.5``.
    """

    def __init__(
        self,
        keys: str | list[str] | tuple[str, ...],
        prob: float = 0.5,
        dim: DimSpec | None = None,
        seed: int | str | None = None,
        filename_key: str = "filename",
    ) -> None:
        super().__init__(keys=keys, dim=dim, seed=seed, filename_key=filename_key)
        self.prob = float(prob)

    def _transform(self, sample: TensorOrAnyDict) -> TensorOrAnyDict:
        if torch.rand(1, generator=self.rng).item() >= self.prob:
            return sample

        # Build planes from DimSpec spatial dims (e.g. (2,3,4) for 3D+channels)
        sd = self.spatial_dims  # e.g. (2, 3, 4)
        planes = [(sd[0], sd[1]), (sd[0], sd[2]), (sd[1], sd[2])]
        plane_idx = int(torch.randint(3, (1,), generator=self.rng).item())
        k = int(torch.randint(1, 4, (1,), generator=self.rng).item())  # 1, 2 or 3
        d1, d2 = planes[plane_idx]

        for key in self.keys:
            if key not in sample:
                continue
            sample[key] = torch.rot90(sample[key], k=k, dims=[d1, d2])

        return sample


class RandomZoom3D(CTFMTransform):
    """Random zoom by cropping and resizing back to the original spatial size.

    Simulates different patient body habitus / scanner FOV by zooming in
    (crop then upsample) or out (pad then downsample).  Zoom-in is implemented
    by taking a random sub-crop of the volume and resizing it back to the
    original ``(D, H, W)``.  Zoom-out pads with zeros before cropping.

    All keys in ``keys`` are cropped with the **same** random bounding box.
    Keys listed in ``mask_keys`` are resampled with nearest-neighbour
    interpolation (preserves binary values); all other keys use trilinear.

    Parameters
    ----------
    keys:
        Keys to transform (e.g. ``["data", "fg_mask"]``).
    prob:
        Probability of applying the transform. Default ``0.5``.
    scale:
        ``(min_scale, max_scale)`` for the zoom factor sampled uniformly.
        ``scale < 1`` means zoom-in (crop a sub-volume); ``scale > 1`` means
        zoom-out (visible volume shrinks, padded region fills the rest).
        Typical: ``[0.85, 1.15]``.
    mask_keys:
        Keys that contain binary masks and must be resampled with
        nearest-neighbour interpolation.  Defaults to ``["fg_mask"]``.
    """

    def __init__(
        self,
        keys: str | list[str] | tuple[str, ...],
        prob: float = 0.5,
        scale: tuple[float, float] = (0.85, 1.15),
        mask_keys: list[str] | tuple[str, ...] | None = None,
        dim: DimSpec | None = None,
        seed: int | str | None = None,
        filename_key: str = "filename",
    ) -> None:
        super().__init__(keys=keys, dim=dim, seed=seed, filename_key=filename_key)
        self.prob = float(prob)
        self.scale = (float(scale[0]), float(scale[1]))
        self.mask_keys: list[str] = list(mask_keys) if mask_keys is not None else ["fg_mask"]

    def _transform(self, sample: TensorOrAnyDict) -> TensorOrAnyDict:
        if torch.rand(1, generator=self.rng).item() >= self.prob:
            return sample

        # Get spatial size from the first available key
        ref = None
        for k in self.keys:
            if k in sample:
                ref = sample[k]
                break
        if ref is None:
            return sample

        # Spatial dims from DimSpec, e.g. (2, 3, 4) for (B, C, D, H, W)
        sd = self.spatial_dims
        D = ref.shape[sd[0]]
        H = ref.shape[sd[1]]
        W = ref.shape[sd[2]]

        # Sample a single scale factor shared by all keys.
        s = self.scale[0] + torch.rand(1, generator=self.rng).item() * (self.scale[1] - self.scale[0])

        if s <= 1.0:
            # Zoom-in: crop a random sub-volume of relative size ``s`` and resize back.
            cd = max(1, int(D * s))
            ch = max(1, int(H * s))
            cw = max(1, int(W * s))
            d0 = int(torch.randint(0, max(1, D - cd + 1), (1,), generator=self.rng).item())
            h0 = int(torch.randint(0, max(1, H - ch + 1), (1,), generator=self.rng).item())
            w0 = int(torch.randint(0, max(1, W - cw + 1), (1,), generator=self.rng).item())
            pads = None
        else:
            # Zoom-out: pad to relative size ``s`` (random placement) and resize back,
            # so the anatomy shrinks and the border is filled with background.
            pd_ = max(0, int(round(D * s)) - D)
            ph_ = max(0, int(round(H * s)) - H)
            pw_ = max(0, int(round(W * s)) - W)
            d0 = int(torch.randint(0, pd_ + 1, (1,), generator=self.rng).item())
            h0 = int(torch.randint(0, ph_ + 1, (1,), generator=self.rng).item())
            w0 = int(torch.randint(0, pw_ + 1, (1,), generator=self.rng).item())
            # F.pad order: (W_left, W_right, H_left, H_right, D_left, D_right)
            pads = (w0, pw_ - w0, h0, ph_ - h0, d0, pd_ - d0)

        # tensor inside NonBatchedTransform is (B, C, D, H, W); crop/pad the last 3 dims.
        for key in self.keys:
            if key not in sample:
                continue
            x = sample[key]  # (B, C, D, H, W) — already has batch dim from NonBatchedTransform
            if x.shape[1] == 0:
                continue  # empty mask channel stack (no masks for this cohort)
            is_mask = key in self.mask_keys
            mode = "nearest" if is_mask else "trilinear"
            if pads is None:
                src = x[..., d0 : d0 + cd, h0 : h0 + ch, w0 : w0 + cw].float()
            else:
                # Background fill: masks → 0, images → their minimum (air for CT, 0 after [0,1] scaling).
                fill = 0.0 if is_mask else float(x.min())
                src = F.pad(x.float(), pads, mode="constant", value=fill)
            # F.interpolate expects (N, C, D, H, W) — our x already has this shape
            resized = F.interpolate(
                src,
                size=(D, H, W),
                mode=mode,
                align_corners=None if mode == "nearest" else False,
            )
            sample[key] = resized.to(x.dtype)

        return sample
