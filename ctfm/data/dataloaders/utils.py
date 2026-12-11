"""Utility functions for the (accelerated) dataloaders of the CTFM framework."""

import logging
from typing import Any, Sequence

import torch

from ctfm.data.dataloaders.devices import (
    DeviceAccelerator,
    create_device_accelerator,
)
from ctfm.data.policies import PadMode
from ctfm.utils import warn_once

logger = logging.getLogger(__name__)

__all__ = [
    "_allocate_padded_batch",
    "_assert_fits",
    "_check_double_buffer_constraints",
    "_copy_block_async",
    "_copy_block_sync",
    "_infer_spatial_sizes",
    "_resolve_pad_size",
    "_resolve_policy_pad_size",
    "_should_enable_pin_memory",
    "_validate_and_infer_layout",
]


def _check_double_buffer_constraints(
    enable_async: bool,
    double_buffer: bool,
    pin_memory: bool,
    accelerator: DeviceAccelerator,
    device: torch.device,
) -> None:
    """Validate double-buffer configuration.

    If double_buffer is enabled, the following constraints must be met:
        - ``enable_async`` must be ``True``
        - ``pin_memory`` must be ``True``
        - ``accelerator`` must support async operations
        - ``accelerator`` must support pin memory

    Will raise a :class:`ValueError` if any of the constraints are not met.

    Args:
        enable_async: Whether asynchronous operations are enabled.
        double_buffer: Whether double buffering is enabled.
        pin_memory: Whether pin memory is enabled.
        accelerator: The accelerator to use.
        device: The device to use.
    """
    if double_buffer and not enable_async:
        raise ValueError("Double buffering requires async operations to be enabled.")
    if double_buffer and not accelerator.supports_async():
        raise ValueError("Double buffering requires a device that supports async operations.")
    if double_buffer and not pin_memory:
        raise ValueError("Double buffering requires pin_memory=True.")
    if pin_memory and not accelerator.supports_pin_memory():
        warn_once(
            f"pin_memory=True has no effect on device {device.type}; proceeding without benefits.",
            logger,
        )


def _validate_and_infer_layout(
    data_list: Sequence[torch.Tensor],
) -> tuple[int, int]:
    """Validate that samples are shaped (:math:`C, \\ast S`) and infer number of channels and length of spatial dimensions.

    - :math:`\\ast S` is the spatial dimensions (e.g. :math:`(H, W, D)` for 3D, :math:`(H, W)` for 2D, etc.)
    - :math:`C` is the number of channels

    Args:
        data_list: The list of tensors to validate.

    Returns:
        The number of channels and the length of spatial dimensions.
    """
    if len(data_list) == 0:
        raise ValueError("Empty batch: `data_list` is empty.")

    first_shape = tuple(data_list[0].shape)
    if len(first_shape) < 1:
        raise ValueError(f"Each tensor in `data_list` must be at least 1D. Got shape: {first_shape}")

    channels = first_shape[0]
    spatial_dims_len = len(first_shape) - 1

    # Check that all samples have the same number of channels and spatial dimensions
    # TODO: Check if needed since collate_fn is expected to handle this
    for i, t in enumerate(data_list):
        if not torch.is_tensor(t):
            raise TypeError(f"All items in `data_list` must be tensors; got {type(t)}")
        if t.ndim != 1 + spatial_dims_len:
            raise ValueError(
                f"Inconsistent dims: expected {1 + spatial_dims_len}D tensors (channels + {spatial_dims_len} spatial "
                f"dimensions), but got {t.ndim}D with shape {tuple(t.shape)} for sample {i} in batch"
            )
        if t.shape[0] != channels:
            raise ValueError(
                f"Inconsistent channel dim across samples: expected channels={channels}, got channels={t.shape[0]} "
                f"for sample {i} in batch"
            )

    return channels, spatial_dims_len


def _infer_spatial_sizes(
    data_list: Sequence[torch.Tensor],
) -> torch.Tensor:
    """Collect per-sample spatial sizes into an (:math:`N, \\ast S`) :class:`~torch.LongTensor` (on CPU).

    Args:
        data_list: The list of tensors to collect spatial sizes from. Each tensor must be shaped (:math:`C, \\ast S`)
            where the length of :math:`\\ast S` is consistent across all tensors.

    Returns:
        The spatial sizes of the samples.

    Example:
        >>> data_list = [torch.randn(1, 2, 3), torch.randn(1, 2, 4)]
        >>> _infer_spatial_sizes(data_list)
        tensor([[2, 3], [2, 4]])
    """
    sizes = [list(t.shape[1:]) for t in data_list]  # drop channels
    return torch.tensor(sizes, dtype=torch.long)  # CPU; will be moved later with the rest


def _resolve_pad_size(
    pad_size: int | Sequence[int] | None,
    spatial_sizes: torch.Tensor,
) -> tuple[int, ...]:
    """Resolve target padding tuple :math:`S_{pad}`, supporting partial trailing dimensions.

    Args:
        pad_size: The target padding size. If None, use per-batch maxima for all dimensions.
        spatial_sizes: The spatial sizes of the samples.

    Returns:
        The target padding tuple :math:`S_{pad}`.

    Note:
        - If `pad_size` is `None`: use per-batch maxima for all dims.
        - If `pad_size` has length :math:`K \\leq S`: apply to trailing :math:`K` dims as "at least these sizes"
          (i.e., per-dim max with the batch maxima).

    Examples:
        >>> spatial_sizes = torch.tensor([[2, 3, 2], [1, 2, 4]])
        >>> _resolve_pad_size(None, spatial_sizes)
        (2, 3, 4)
        >>> _resolve_pad_size((1, 5, 6), spatial_sizes)
        (2, 5, 6)
        >>> _resolve_pad_size((1, 2, 3), spatial_sizes)
        (2, 3, 4)
        >>> _resolve_pad_size((7, 8, 9), spatial_sizes)
        (7, 8, 9)
        >>> _resolve_pad_size((8,), spatial_sizes)
        (2, 3, 8)
        >>> _resolve_pad_size((2,), spatial_sizes)
        (2, 3, 4)
    """
    S = spatial_sizes.shape[1]
    maxima = spatial_sizes.max(dim=0).values.tolist()  # length S

    if pad_size is None:
        return tuple(int(m) for m in maxima)

    if isinstance(pad_size, int):
        pad = (pad_size,)
    else:
        pad = tuple(int(x) for x in pad_size)
    K = len(pad)
    if K > S:
        raise ValueError(f"pad_size length {K} exceeds number of spatial dims {S}.")

    # Start from per-batch maxima, then override trailing K dims with per-dim max
    out = [int(m) for m in maxima]
    for i in range(K):
        j = S - K + i  # trailing dims
        out[j] = max(out[j], pad[i])
    return tuple(out)


def _allocate_padded_batch(
    N: int,
    C: int,
    S_pad: Sequence[int],
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Allocate the :math:`(N, C, \\ast S_\\text{pad})` destination tensor.

    Args:
        N: The number of samples in the batch.
        C: The number of channels.
        S_pad: The target padding size.
        dtype: The data type of the tensor.
        device: The device to allocate the tensor on.

    Returns:
        The allocated tensor :math:`(N, C, \\ast S_\\text{pad})` on device.
    """
    return torch.zeros((N, C, *S_pad), dtype=dtype, device=device)


def _make_spatial_slices(target_spatial: Sequence[int]) -> tuple[slice, ...]:
    """Build tuple of slices for spatial dims, e.g. :math:`[:H, :W, :D, ...]`.

    Args:
        target_spatial: The target spatial dimensions.

    Returns:
        The tuple of slices for spatial dims.
    """
    return tuple(slice(0, int(x)) for x in target_spatial)


def _copy_block_sync(
    src: torch.Tensor,
    dst: torch.Tensor,
    spatial_sizes_row: Sequence[int],
) -> None:
    """Synchronous copy into the top-left-front block :math:`[:H, :W, :D, ...]`.

    Args:
        src: The source tensor.
        dst: The destination tensor.
        spatial_sizes_row: The spatial sizes of the source tensor.
    """
    spatial_slices = _make_spatial_slices(spatial_sizes_row)
    dst[(...,) + spatial_slices].copy_(src)


def _copy_block_async(
    accelerator: DeviceAccelerator,
    stream: Any,
    src: torch.Tensor,
    dst: torch.Tensor,
    spatial_sizes_row: Sequence[int],
) -> None:
    """Asynchronous copy into the top-left-front block :math:`[:H, :W, :D, ...]` via accelerator.

    Args:
        accelerator: The accelerator to use.
        stream: The stream to use.
        src: The source tensor.
        dst: The destination tensor.
        spatial_sizes_row: The spatial sizes of the source tensor.
    """
    spatial_slices = _make_spatial_slices(spatial_sizes_row)
    accelerator.copy_async(src, dst[(...,) + spatial_slices], stream)


def _assert_fits(src_sizes: Sequence[int], pad_sizes: Sequence[int]) -> None:
    """Ensure each spatial size is <= its corresponding pad size.

    Args:
        src_sizes: The spatial sizes of the source tensor.
        pad_sizes: The target padding sizes.
    """
    for i, (s, p) in enumerate(zip(src_sizes, pad_sizes)):
        if s > p:
            raise ValueError(
                f"Tensor spatial dim {i}={s} exceeds padded dim {p}. Consider increasing pad_size or enabling auto-pad."
            )


def _should_enable_pin_memory(device: torch.device) -> bool:
    """Determine if pin_memory should be enabled based on device capabilities.

    Args:
        device: The device to check.

    Returns:
        Whether pin_memory should be enabled.
    """
    # Create a temporary accelerator to check pin_memory support
    accelerator = create_device_accelerator(device)
    return accelerator.supports_pin_memory()


def _ceil_to_multiple_1d(x: torch.Tensor, k: int) -> torch.Tensor:
    """Ceil to multiple of :math:`k`.

    Args:
        x: The tensor to ceil to multiple of k.
        k: The multiple to ceil to.
    """
    if k == 0:
        return x
    if k == 1:
        return x
    if k < 0:
        raise ValueError(f"k must be positive, got {k}")
    return ((x + (k - 1)) // k) * k


def _resolve_policy_pad_size(
    mode: PadMode,
    spatial_sizes: torch.Tensor,  # (N, S)
    pad_to: Sequence[int] | int | None = None,
    multiple_of: int | None = None,
    align: Sequence[int] | int | None = None,
) -> tuple[int, ...]:
    """Resolve the pad size for a given mode.

    Args:
        mode: The mode to use for padding.
        spatial_sizes: The spatial sizes of the samples.
        pad_to: The pad size to use for the fixed mode.
        multiple_of: The multiple of the pad size to use for the multiple of mode.
        align: The alignment of the pad size to use for the align mode.
            Each padded dimension is rounded up to a multiple of some alignment value(s).

    Returns:
        The pad size for the given mode.

    Examples:
        >>> spatial_sizes = torch.tensor([[2, 3, 2], [1, 2, 4], [1, 1, 7]])
        >>> print(_resolve_policy_pad_size("max_in_batch", spatial_sizes))
        >>> print(_resolve_policy_pad_size("fixed", spatial_sizes, pad_to=(1, 5, 6)))
        >>> print(_resolve_policy_pad_size("multiple_of", spatial_sizes, multiple_of=3))
        >>> print(_resolve_policy_pad_size("power_of_two", spatial_sizes))
        >>> print(_resolve_policy_pad_size("ceil_to", spatial_sizes, pad_to=(7, 8, 9)))
        >>> print(_resolve_policy_pad_size("fixed", spatial_sizes, align=(1, 2, 3)))
        (2, 3, 7)
        (2, 5, 7)
        (3, 3, 9)
        (2, 4, 8)
        (7, 8, 9)
        (2, 4, 9)
    """

    maxima = spatial_sizes.max(dim=0).values  # (S,)

    if mode == PadMode.FIXED:
        out = torch.tensor(_resolve_pad_size(pad_to, spatial_sizes), dtype=torch.long)
    elif mode == PadMode.MAX_IN_BATCH:
        out = maxima
    elif mode == PadMode.MULTIPLE_OF:
        k = int(multiple_of or 1)
        out = _ceil_to_multiple_1d(maxima, k)
    elif mode == PadMode.POWER_OF_TWO:
        out = torch.pow(2, torch.ceil(torch.log2(maxima.float()))).long()
    else:  # PadMode.CEIL_TO:
        tgt = torch.tensor(_resolve_pad_size(pad_to, spatial_sizes), dtype=torch.long)
        out = torch.maximum(maxima, tgt)

    if align is not None:
        if isinstance(align, int):
            align = (align,) * out.numel()
        aligned = []
        for i, a in enumerate(align):
            ai = int(a)
            aligned.append(int(((out[i] + (ai - 1)) // ai) * ai))
        out = torch.tensor(aligned, dtype=torch.long)

    return tuple(int(x) for x in out.tolist())
