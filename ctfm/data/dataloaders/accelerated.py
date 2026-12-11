"""Accelerated dataloader for the CTFM framework.

This module defines an accelerated dataloader that works with any device type.
It is a wrapper around the :class:`torch.utils.data.DataLoader` class that
provides device-specific acceleration features.

The accelerated dataloader supports:
- Device-specific optimizations (CPU, CUDA, MPS)
- Asynchronous data transfer
- Double buffering for improved performance
- Automatic batch padding and spatial size tracking
- Device transforms for on-device preprocessing
"""

import logging
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable, Iterable, Iterator, Self

import torch
import torch.nn as nn
from torch.utils.data import DataLoader as TorchDataLoader
from torch.utils.data import Dataset
from typing_extensions import override

from ctfm.data.dataloaders.base import DataLoader
from ctfm.data.dataloaders.devices import (
    DeviceAccelerator,
    create_device_accelerator,
    resolve_device,
)
from ctfm.data.dataloaders.utils import (
    _allocate_padded_batch,
    _assert_fits,
    _check_double_buffer_constraints,
    _copy_block_async,
    _copy_block_sync,
    _infer_spatial_sizes,
    _resolve_policy_pad_size,
    _validate_and_infer_layout,
)
from ctfm.data.policies import StagingSettings
from ctfm.data.samplers import Sampler
from ctfm.data.transforms.base import CTFMTransform
from ctfm.data.transforms.compose import Compose
from ctfm.data.transforms.utils import (
    attach_dim_to_transforms,
    transforms_to_device,
)
from ctfm.utils import warn_once

logger = logging.getLogger(__name__)

__all__ = ["AcceleratedDataLoader", "AcceleratedDataLoaderImpl"]


class AcceleratedDataLoaderImpl(TorchDataLoader):
    r"""Generic accelerated dataloader implementation that works with any device.

    This class extends PyTorch's DataLoader with device-specific acceleration
    features including async transfers, double buffering, and automatic batch
    padding. It automatically detects the target device and applies appropriate
    optimizations.

    Args:
        device_transforms: Optional transform function to apply after moving data to device.
            Should accept and return a batch dictionary.
        device: Target device for data transfer. If :obj:`None`, automatically detected.
        enable_async: Whether to enable asynchronous data transfer when supported by device. Default is ``True``.
        double_buffer: Whether to use double buffering for improved throughput. Requires
            ``enable_async=True`` and device support. Default is ``False``.
        collate_fn: Custom collate function for batching samples. If this doesn't return a list of tensors,
            the data will not be moved to device or padded.
        pin_memory: Whether to pin memory for faster CPU to GPU transfer. Default is ``False``.
        staging_settings: Settings for batch staging and padding policies. If :obj:`None`, default settings
            will be used. It includes the :attr:`~ctfm.data.policies.StagingSettings.pad_policies`
            (indicating the padding policy for each key), :attr:`~ctfm.data.policies.StagingSettings.follows`
            (indicating the follow relationship between keys), and
            :attr:`~ctfm.data.policies.StagingSettings.default_policy` (indicating the default padding policy for
            keys not explicitly defined in :attr:`~ctfm.data.policies.StagingSettings.pad_policies`).
        kwargs: Additional arguments passed to :class:`torch.utils.data.DataLoader`.

    Raises:
        ValueError: If ``collate_fn`` is :obj:`None`.
        ValueError: If double buffering is enabled but async is disabled or device doesn't support it.
    """

    def __init__(
        self,
        device_transforms: CTFMTransform | list[CTFMTransform] | None = None,
        device: torch.device | None = None,
        enable_async: bool = True,
        double_buffer: bool = False,
        collate_fn: Callable | None = None,
        pin_memory: bool = False,
        staging_settings: StagingSettings | None = None,
        **kwargs,
    ) -> None:
        """Inits :class:`AcceleratedDataLoaderImpl`.

        Args:
            device_transforms: Optional transform function to apply after moving data to device.
                Should accept and return a batch dictionary.
            device: Target device for data transfer. If :obj:`None`, automatically detected.
            enable_async: Whether to enable asynchronous data transfer when supported by device. Default is ``True``.
            double_buffer: Whether to use double buffering for improved throughput. Requires
                ``enable_async=True`` and device support. Default is ``False``.
            collate_fn: Custom collate function for batching samples. If this doesn't return a list of tensors,
                the data will not be moved to device or padded.
            pin_memory: Whether to pin memory for faster CPU to GPU transfer. Default is ``False``.
            staging_settings: Settings for batch staging and padding policies. If :obj:`None`, default settings
                will be used. It includes the :attr:`~ctfm.data.policies.StagingSettings.pad_policies`
                (indicating the padding policy for each key), :attr:`~ctfm.data.policies.StagingSettings.follows`
                (indicating the follow relationship between keys), and
                :attr:`~ctfm.data.policies.StagingSettings.default_policy` (indicating the default padding policy
                for keys not explicitly defined in :attr:`~ctfm.data.policies.StagingSettings.pad_policies`).
            kwargs: Additional arguments passed to :class:`torch.utils.data.DataLoader`.
        """
        if collate_fn is None:
            logger.warning(
                f"An accelerated dataloader must have a not None `collate_fn`. Received collate_fn=`{collate_fn}`."
                f"This will possibly cause errors."
            )

        super().__init__(collate_fn=collate_fn, pin_memory=pin_memory, **kwargs)
        self._device_transforms = (
            None
            if device_transforms is None
            else Compose(device_transforms if isinstance(device_transforms, list) else [device_transforms])  # type: ignore[arg-type]
        )
        self._enable_async = enable_async
        self._double_buffer = double_buffer

        self._device = resolve_device(device)
        self._accelerator = create_device_accelerator(self._device)

        _check_double_buffer_constraints(
            self._enable_async,
            self._double_buffer,
            pin_memory,
            self._accelerator,
            self._device,
        )

        self._staging_settings = staging_settings or StagingSettings()

    @override
    def __iter__(self) -> Any:
        """Create an iterator for the accelerated dataloader.

        Returns:
            Iterator that yields accelerated batches with device-specific optimizations.
        """
        return self._Iterator(
            super().__iter__(),
            self._device,
            self._accelerator,
            self._device_transforms,
            self._enable_async,
            self._double_buffer,
            self._staging_settings,
        )

    class _Iterator:
        """Internal iterator for accelerated data loading.

        This iterator handles the device-specific acceleration logic including
        async transfers, double buffering, and batch staging.

        Args:
            base_iterator: Base PyTorch DataLoader iterator.
            device: Target device for data transfer.
            accelerator: Device-specific accelerator instance.
            device_transforms: Optional transform function to apply after device transfer. Default is :obj:`None`.
            enable_async: Whether async transfers are enabled. Default is ``True``.
            double_buffer: Whether double buffering is enabled.
                ``enable_async=True`` and device support. Default is ``False``.
            staging_settings: Settings for batch staging and padding policies. If :obj:`None`, default settings
                will be used. Default is :obj:`None`.
        """

        def __init__(
            self,
            base_iterator: Iterator[Any],
            device: torch.device,
            accelerator: DeviceAccelerator,
            device_transforms: nn.Module | Callable | None = None,
            enable_async: bool = True,
            double_buffer: bool = False,
            staging_settings: StagingSettings | None = None,
        ) -> None:
            """Inits :class:`AcceleratedDataLoaderImpl._Iterator`.

            Args:
                base_iterator: Base PyTorch DataLoader iterator.
                device: Target device for data transfer.
                accelerator: Device-specific accelerator instance.
                device_transforms: Optional transform function to apply after device transfer. Default is :obj:`None`.
                enable_async: Whether async transfers are enabled. Default is ``True``.
                double_buffer: Whether double buffering is enabled.
                    ``enable_async=True`` and device support. Default is ``False``.
                staging_settings: Settings for batch staging and padding policies. If :obj:`None`, default settings
                    will be used. Default is :obj:`None`.
            """
            self._base_iterator = base_iterator

            self._device = device
            self._accelerator = accelerator
            self._device_transforms = device_transforms

            self._enable_async = enable_async and accelerator.supports_async()
            self._double_buffer = double_buffer and self._enable_async

            self._staging_settings = staging_settings or StagingSettings()

            self._executor: ThreadPoolExecutor | None = None
            self._stream: Any | None = None
            self._future: Future | None = None

            if self._double_buffer:
                self._executor = ThreadPoolExecutor(max_workers=1)
                self._stream = self._accelerator.create_stream()

        def __iter__(self) -> Self:
            """Return self as an iterator.

            Returns:
                Self reference for iteration.
            """
            return self

        def __next__(self) -> dict[str, Any]:
            """Get the next accelerated batch.

            Returns:
                Batch dictionary with data moved to device and optionally padded.

            """
            if self._double_buffer:
                return self._next_async()

            try:
                batch = next(self._base_iterator)
                return self._stage_batch(batch)
            except StopIteration:
                self._shutdown()
                raise

        def _next_async(self) -> dict[str, Any]:
            """Process next batch asynchronously with double buffering.

            This method overlaps computation and data transfer by using
            a background thread and device stream.

            Returns:
                Processed batch with data on device.

            Raises:
                StopIteration: When the base iterator is exhausted.
            """
            if self._future is None:
                try:
                    first = next(self._base_iterator)
                except StopIteration:
                    self._shutdown()
                    raise
                self._future = self._executor.submit(self._stage_batch, first)

            # Finish current batch
            staged = self._future.result()
            self._accelerator.wait_stream(self._stream)

            # Kick off next staging
            try:
                nxt = next(self._base_iterator)
                self._future = self._executor.submit(self._stage_batch, nxt)
            except StopIteration:
                self._future = None

            return staged

        def _shutdown(self) -> None:
            """Clean up resources used by the iterator.

            Shuts down the thread executor if double buffering was enabled.
            """
            if self._executor is not None:
                self._executor.shutdown(wait=True)

        def _plan_sizes(self, batch: dict[str, list[torch.Tensor]]) -> dict[str, tuple[int, ...]]:
            """Compute target ``S_pad`` (i.e. padding size) per tensor key, applying follow relationships.

            Args:
                batch: The batch to stage.

            Returns:
                The target ``S_pad`` (i.e. padding size) per tensor key.
            """
            sizes: dict[str, torch.Tensor] = {}
            pads: dict[str, tuple[int, ...]] = {}

            # 1) gather spatial sizes per tensor key
            for k, v in batch.items():
                if isinstance(v, list) and v and torch.is_tensor(v[0]):
                    _, _ = _validate_and_infer_layout(v)
                    sizes[k] = _infer_spatial_sizes(v)

            # 2) compute pads for independent keys (i.e. keys that are not followed by any other key)
            for k, sz in sizes.items():
                if self._staging_settings.follows and k in self._staging_settings.follows:
                    continue
                policy = (self._staging_settings.pad_policies).get(k, self._staging_settings.default_policy)
                pads[k] = _resolve_policy_pad_size(
                    mode=policy.mode,
                    spatial_sizes=sz,
                    pad_to=policy.pad_to,
                    multiple_of=policy.multiple_of,
                    align=policy.align,
                )

            # 3) apply follow relationships (i.e. if a key follows another key, use the pad size of the followed key)
            if self._staging_settings.follows:
                for k, f in self._staging_settings.follows.items():
                    ref = f.follow
                    if ref not in pads:
                        # If ref follows someone else, it should already be resolved via 2) or this loop
                        if ref not in sizes:
                            raise KeyError(f"FollowSpec: reference key '{ref}' not present in batch.")
                    pads[k] = pads[ref]

            return pads

        def _stage_key(
            self, name: str, tensors: list[torch.Tensor], S_pad: tuple[int, ...], pad_value: float
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """Stage a key of the batch.

            Args:
                name: The name of the key to stage. Currently not used.
                tensors: The tensors to stage.
                S_pad: The padding size to use.
                pad_value: The padding value to use.

            Returns:
                The staged tensors and their spatial sizes.
            """
            C, _ = _validate_and_infer_layout(tensors)
            spatial_sizes_cpu = _infer_spatial_sizes(tensors)
            for row in spatial_sizes_cpu.tolist():
                _assert_fits(row, S_pad)

            dst = _allocate_padded_batch(N=len(tensors), C=C, S_pad=S_pad, dtype=tensors[0].dtype, device=self._device)
            if pad_value != 0:
                dst.fill_(pad_value)

            if self._enable_async and self._double_buffer:
                for i, src in enumerate(tensors):
                    _copy_block_async(self._accelerator, self._stream, src, dst[i, ...], spatial_sizes_cpu[i].tolist())
            else:
                for i, src in enumerate(tensors):
                    _copy_block_sync(src, dst[i, ...], spatial_sizes_cpu[i].tolist())

            spatial_sizes = spatial_sizes_cpu.to(self._device, non_blocking=self._enable_async)

            return dst, spatial_sizes

        def _stage_batch(self, batch: dict[str, list]) -> dict[str, Any]:
            """Stage a batch.

            Args:
                batch: The batch to stage.

            Returns:
                The staged batch.
            """
            # Compute target pads per key
            pads = self._plan_sizes(batch)
            staged: dict[str, Any] = {}
            sizes_pack: dict[str, torch.Tensor] = {}

            for k, v in batch.items():
                if not (isinstance(v, list) and v and torch.is_tensor(v[0])):
                    # Warn once if item is not a list of tensors and therefore won't be moved to device
                    if torch.is_tensor(v):
                        warn_once(
                            f"Key '{k}' contains a tensor (shape: {v.shape}) instead of a list of tensors. "
                            f"This item will not be moved to device or padded. Consider using ListCollateFn "
                            f"for accelerated dataloaders with device transforms.",
                            logger=logger,
                        )
                    staged[k] = v
                    continue
                policy = (self._staging_settings.pad_policies or {}).get(k, self._staging_settings.default_policy)
                S_pad = pads[k]
                data, sizes = self._stage_key(k, v, S_pad, pad_value=policy.pad_value)
                staged[k] = data
                sizes_pack[f"{k}_spatial_sizes"] = sizes

            result = self._device_transforms(staged | sizes_pack) if self._device_transforms else staged | sizes_pack

            return result


class AcceleratedDataLoader(DataLoader):
    """Generic accelerated dataloader that works with any device type.

    This class provides a factory for creating accelerated dataloader instances
    with device-specific optimizations. It automatically handles device detection
    and applies appropriate acceleration strategies.

    Args:
        device_transforms: Optional transform function to apply after moving data to device.
            Should accept and return a batch dictionary.
        enable_async: Whether to enable asynchronous data transfer when supported by device.
            Default is ``True`` and device support.
        double_buffer: Whether to use double buffering for improved throughput. Requires
            ``enable_async=True`` and device support. Default is ``False``.
        batch_size: Number of samples per batch. If None, batch_size must be specified
            in the :meth:`__call__` method. Default is 1.
        pin_memory: Whether to pin memory for faster CPU to GPU transfer if supported by device. Default is ``False``.
        num_workers: Number of subprocesses for data loading. 0 means data will be loaded
            in the main process. Default is ``0``.
        collate_fn: Custom collate function for batching samples. If this doesn't return a list of tensors,
            the data will not be moved to device or padded.
        prefetch_factor: Number of batches loaded in advance by each worker. Only used when
            ``num_workers > 0``. Default is :obj:`None`.
        staging_settings: Settings for batch staging and padding policies. If :obj:`None`, default settings
            will be used. It includes the :attr:`~ctfm.data.policies.StagingSettings.pad_policies`
            (indicating the padding policy for each key), :attr:`~ctfm.data.policies.StagingSettings.follows`
            (indicating the follow relationship between keys), and
            :attr:`~ctfm.data.policies.StagingSettings.default_policy` (indicating the default padding policy
            for keys not explicitly defined in :attr:`~ctfm.data.policies.StagingSettings.pad_policies`).
    """

    def __init__(
        self,
        device_transforms: CTFMTransform | list[CTFMTransform] | None = None,
        enable_async: bool = True,
        double_buffer: bool = False,
        batch_size: int | None = 1,
        num_workers: int = 0,
        pin_memory: bool = False,
        collate_fn: Callable[..., Any] | None = None,
        prefetch_factor: int | None = None,
        staging_settings: StagingSettings | None = None,
    ) -> None:
        """Inits :class:`AcceleratedDataLoader`.

        Args:
            device_transforms: Optional transform function to apply after moving data to device.
                Should accept and return a batch dictionary.
            enable_async: Whether to enable asynchronous data transfer when supported by device.
                Default is ``True``.
            double_buffer: Whether to use double buffering for improved throughput. Requires
                ``enable_async=True`` and device support. Default is ``False``.
            batch_size: Number of samples per batch. If None, batch_size must be specified
                in the :meth:`__call__` method. Default is 1.
            pin_memory: Whether to pin memory for faster CPU to GPU transfer if supported by device.
                Default is ``False``.
            num_workers: Number of subprocesses for data loading. 0 means data will be loaded
                in the main process. Default is ``0``.
            collate_fn: Custom collate function for batching samples. If this doesn't return a list of tensors,
                the data will not be moved to device or padded.
            prefetch_factor: Number of batches loaded in advance by each worker. Only used when
                ``num_workers > 0``. Default is :obj:`None`.
            staging_settings: Settings for batch staging and padding policies. If :obj:`None`, default settings
                will be used. It includes the :attr:`~ctfm.data.policies.StagingSettings.pad_policies`
                (indicating the padding policy for each key), :attr:`~ctfm.data.policies.StagingSettings.follows`
                (indicating the follow relationship between keys), and
                :attr:`~ctfm.data.policies.StagingSettings.default_policy` (indicating the default padding policy
                for keys not explicitly defined in :attr:`~ctfm.data.policies.StagingSettings.pad_policies`).

        Raises:
            ValueError: If double buffering is enabled but async is disabled or device doesn't support it.
        """
        super().__init__(
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=collate_fn,
            prefetch_factor=prefetch_factor,
        )
        self._device_transforms = device_transforms
        self._enable_async = enable_async
        self._double_buffer = double_buffer
        self._staging_settings = staging_settings or StagingSettings()

    @override
    def __call__(
        self,
        dataset: Dataset,
        sampler: Sampler | Iterable | None = None,
        batch_sampler: Sampler[list] | Iterable[list] | None = None,
        device: torch.device | None = None,
    ) -> AcceleratedDataLoaderImpl:
        """Creates an accelerated dataloader instance.

        Args:
            dataset: Dataset to load data from.
            sampler: Sampler for selecting samples. Mutually exclusive with batch_sampler.
            batch_sampler: Sampler for selecting batches. Mutually exclusive with sampler.
            device: Target device for data transfer. If None, automatically detected.

        Returns:
            Configured accelerated dataloader instance ready for iteration.
        """

        logger_msg = (
            f"Initializing dataloader {self.__class__.__name__} on {device} with "
            f"collate_fn={self._collate_fn.__class__.__name__}, "
            f"num_workers={self.num_workers}, pin_memory={self.pin_memory}, "
        )

        if self._device_transforms:
            if hasattr(dataset, "datasets"):
                datasets_list = getattr(dataset, "datasets", [])
                dim = getattr(datasets_list[0], "dim", None) if datasets_list else None
            else:
                dim = getattr(dataset, "dim", None)
            if dim is not None:
                attach_dim_to_transforms(self._device_transforms, dim, replace_existing=False)
            if device is not None:
                transforms_to_device(self._device_transforms, device)

        if batch_sampler is not None:
            if sampler is not None:
                logger.warning(
                    "`batch_sampler` provided but `sampler` is also provided; ignoring `batch_size` and `sampler`."
                )
            logger.info(logger_msg + f"batch_sampler={batch_sampler.__class__.__name__}")
            return AcceleratedDataLoaderImpl(
                dataset=dataset,
                device_transforms=self._device_transforms,
                device=device,
                enable_async=self._enable_async,
                double_buffer=self._double_buffer,
                collate_fn=self._collate_fn,
                pin_memory=self.pin_memory,
                batch_size=1,
                num_workers=self._num_workers,
                sampler=None,
                batch_sampler=batch_sampler,
                prefetch_factor=self._prefetch_factor,
                staging_settings=self._staging_settings,
            )
        else:
            logger.info(logger_msg + f"sampler={sampler.__class__.__name__}, batch_size={self.batch_size}")
            return AcceleratedDataLoaderImpl(
                dataset=dataset,
                device_transforms=self._device_transforms,
                device=device,
                enable_async=self._enable_async,
                double_buffer=self._double_buffer,
                collate_fn=self._collate_fn,
                pin_memory=self.pin_memory,
                batch_size=self.batch_size,
                num_workers=self._num_workers,
                sampler=sampler,
                batch_sampler=None,
                prefetch_factor=self._prefetch_factor,
                staging_settings=self._staging_settings,
            )
