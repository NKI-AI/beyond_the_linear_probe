"""Utility functions for dimension-agnostic tensor transforms.

These helpers operate on channel-first tensors with arbitrary leading
dimensions and an arbitrary number of spatial dimensions. All functions are
pure and do not mutate input tensors in-place.
"""

from collections import deque
from typing import Any, Generator, Iterable

import torch
import torch.nn as nn

from ctfm.data.transforms.base import CTFMTransform, NonBatchedTransform
from ctfm.data.transforms.compose import Compose
from ctfm.data.transforms.dim import DimSpec, get_dim_indices

__all__ = [
    "attach_dim_to_transforms",
    "iter_ctfm_transforms",
    "make_channel_broadcastable",
    "sample_dim_indices",
    "transforms_to_device",
    "validate_param_shape",
    "validate_params",
]


def validate_param_shape(
    name: str,
    value: Any,
    per_channel: bool,
    has_channels: bool,
    expected_channels: int | None = None,
) -> None:
    """Validate shape compatibility for scalar or per-channel parameters.

    Args:
        name: Parameter name for error messages.
        value: Parameter value to validate.
        per_channel: Whether per-channel processing is enabled.
        has_channels: Whether the data has channels.
        expected_channels: Expected number of channels (for length validation).

    Raises:
        ValueError: If parameter validation fails.

    Rules:
        - If has_channels=False → only scalars are allowed.
        - If has_channels=True:
            - per_channel=False → only scalars allowed.
            - per_channel=True → scalars or sequences allowed.
              If sequences, must match expected_channels if provided.
    """
    # No channels → only scalars allowed
    if not has_channels:
        if isinstance(value, (list, tuple)):
            raise ValueError(f"{name} provided as sequence but has_channels=False")
        return

    # Has channels → global mode must use scalars
    if not per_channel and isinstance(value, (list, tuple)):
        raise ValueError(f"{name} must be scalar when per_channel=False")

    # per_channel=True → if both list/tuple and expected_channels known, validate lengths
    if per_channel and isinstance(value, (list, tuple)) and expected_channels is not None:
        if len(value) != expected_channels:
            raise ValueError(f"{name} length {len(value)} != expected_channels {expected_channels}")


def validate_params(
    params: dict[str, Any],
    per_channel: bool,
    dim: DimSpec | None,
    tensor: torch.Tensor | None = None,
) -> None:
    """Validate multiple parameters for per-channel compatibility.

    Args:
        params: Dictionary of parameter names to values.
        per_channel: Whether per-channel processing is enabled.
        dim: Dimension specification.
        tensor: Optional tensor to extract channel count from.

    Raises:
        ValueError: If any parameter validation fails.
    """
    if dim is None:
        return

    if per_channel and not dim.has_channels:
        raise ValueError("per_channel=True requires has_channels=True")

    expected_channels = None
    if tensor is not None and dim.has_channels:
        channels_dim, _, _ = get_dim_indices(dim)
        # ignore type error because has_channels is True, so the error is a false positive
        expected_channels = tensor.shape[channels_dim]  # type: ignore

    for name, value in params.items():
        validate_param_shape(name, value, per_channel, dim.has_channels, expected_channels)


def _expect_rank(x: torch.Tensor, spatial_ndims: int, has_channels: bool, has_temporal: bool) -> None:
    """Validate that the tensor rank matches a batch-first layout.

    A *batch-first* tensor has its first dimension representing the batch (:math:`B`),
    followed by optional channel (:math:`C`) and temporal (:math:`T`) dimensions,
    and finally the spatial dimensions (:math:`S_1, ..., S_k`):

    .. math::

        [B][C?][T?][S_1 ... S_k]

    Examples:
        >>> x = torch.randn(8, 3, 128, 128)      # (B,C,H,W)
        >>> _expect_rank(x, spatial_ndims=2, has_channels=True, has_temporal=False)
        # OK

        >>> y = torch.randn(8, 3, 4, 128, 128)   # (B,C,T,H,W)
        >>> _expect_rank(y, spatial_ndims=2, has_channels=True, has_temporal=True)
        # OK

    Args:
        x: Input tensor.
        spatial_ndims: Number of spatial dimensions per sample (e.g., ``2`` for :math:`H,W` or ``3``
            for :math:`D,H,W`, etc.).
        has_channels: Whether a channel (:math:`C`) dimension is present.
        has_temporal: Whether a temporal/parametric (:math:`T`) dimension is present.

    Raises:
        ValueError: If the tensor rank does not match the expected batch-first layout.
    """
    expected = 1 + spatial_ndims + (1 if has_channels else 0) + (1 if has_temporal else 0)
    if x.dim() != expected:
        raise ValueError(
            f"Expected rank {expected} for batch-first layout [B][C?][T?][S...], "
            f"but got {x.dim()} (shape: {tuple(x.shape)})."
        )


def sample_dim_indices(
    x: torch.Tensor,
    spatial_ndims: int,
    *,
    has_channels: bool,
    has_temporal: bool = False,
) -> tuple[int, ...]:
    """Return all non-batch dimension indices for a batch-first tensor.

    This includes channel (:math:`C`), temporal (:math:`T`), and spatial dimensions
    (:math:`S_1 ... S_k`), i.e., all dimensions except the batch dimension (:math:`B`).

    Examples:
        >>> x = torch.randn(8, 3, 128, 128)      # (B,C,H,W)
        >>> sample_dim_indices(x, spatial_ndims=2, has_channels=True)
        (1, 2, 3)

        >>> y = torch.randn(8, 3, 4, 128, 128)   # (B,C,T,H,W)
        >>> sample_dim_indices(y, spatial_ndims=2, has_channels=True, has_temporal=True)
        (1, 2, 3, 4)

    Args:
        x: Input tensor in batch-first layout.
        spatial_ndims: Number of spatial dimensions per sample.
        has_channels: Whether a channel (:math:`C`) dimension is present.
        has_temporal: Whether a temporal/parametric (:math:`T`) dimension is present.

    Returns:
        Tuple of all sample dimension indices (excluding batch dim ``0``).
    """
    _expect_rank(x, spatial_ndims, has_channels, has_temporal)
    return tuple(range(1, x.dim()))


def make_channel_broadcastable(
    param: torch.Tensor,
    x: torch.Tensor,
    spatial_ndims: int,
    *,
    has_channels: bool,
    has_temporal: bool = False,
) -> torch.Tensor:
    """Make a scalar or :math:`(C,)` tensor broadcastable over ``x``'s sample dims.

    Target broadcast layout matches :math:`[B][C?][T?][S_1 \\ldots S_k]`.

    - Scalar ``param`` is reshaped to ones over all sample dims.
    - 1D ``param`` with shape :math:`(C,)` requires channels to be present and :math:`C` to
      match the number of channels in ``x``; it will be placed at the channel dim.

    Args:
        param: Scalar or per-channel vector :math:`(C,)`.
        x: Reference tensor (batch-first).
        spatial_ndims: Number of spatial dims per sample.
        has_channels: Whether a channel (:math:`C`) dim is present in :math:`x`.
        has_temporal: Whether a temporal (:math:`T`) dim is present in ``x``.

    Returns:
        A view of ``param`` that broadcasts over ``x``.

    Raises:
        ValueError: If ``param`` is not scalar/1D; if channels are absent for a :math:`(C,)` param;
            or if channel length mismatches ``x``.
    """
    _expect_rank(x, spatial_ndims, has_channels, has_temporal)

    if param.ndim > 1:
        raise ValueError("Parameter must be scalar or 1D with shape (C,)")

    if param.ndim == 0:
        # Scalar → ones across all sample dims (batch left broadcastable with size 1).
        view = (1,) + ((1,) if has_channels else ()) + ((1,) if has_temporal else ()) + (1,) * spatial_ndims
        return param.view(*view)

    # 1D (C,) parameter
    if not has_channels:
        raise ValueError("Per-channel parameter (C,) requires has_channels=True")
    c_dim = 1  # channel is at dim 1 in batch-first layout
    num_channels = x.size(c_dim)
    if param.size(0) != num_channels:
        raise ValueError(f"Parameter length {param.size(0)} != channel count {num_channels}")

    view = (1,) + (num_channels,) + ((1,) if has_temporal else ()) + (1,) * spatial_ndims
    return param.view(*view)


def iter_ctfm_transforms(
    module: NonBatchedTransform | Compose | Iterable[nn.Module] | nn.Module | None,
) -> Generator[CTFMTransform, None, None]:
    """Iterate over :class:`~ctfm.data.transforms.base.CTFMTransform` instances within a transform pipeline.

    Traverses different pipeline constructs:
      - wrappers exposing ``.inner`` (e.g., :class:`~ctfm.data.transforms.base.NonBatchedTransform`)
      - containers exposing ``.transforms`` (e.g., :class:`~ctfm.data.transforms.compose.Compose`)
      - plain iterables of modules (lists, tuples, :class:`~torch.nn.ModuleList`)

    Args:
        module: Root module or an iterable of modules. Can be :obj:`None` to return an empty generator.

    Yields:
        Each contained :class:`~ctfm.data.transforms.base.CTFMTransform` leaf.
    """
    if module is None:
        return

    stack: deque[nn.Module] = deque()

    # Seed the stack from either a single module or an iterable
    if isinstance(module, nn.Module):
        stack.append(module)
    elif isinstance(module, Iterable):
        for m in module:
            if isinstance(m, nn.Module):
                stack.append(m)
    else:
        return

    while stack:
        m = stack.pop()

        # Unwrap inner wrappers (e.g., NonBatchedTransform)
        inner = getattr(m, "inner", None)
        if isinstance(inner, nn.Module):
            stack.append(inner)
            continue

        # Descend into containers (e.g., Compose)
        transforms = getattr(m, "transforms", None)
        if isinstance(transforms, (list, tuple, nn.ModuleList)):
            for t in transforms:
                if isinstance(t, nn.Module):
                    stack.append(t)
            continue

        # Yield leaf transforms
        if isinstance(m, CTFMTransform):
            yield m


def attach_dim_to_transforms(
    module: NonBatchedTransform | Compose | Iterable[nn.Module] | nn.Module | None,
    dim: DimSpec,
    replace_existing: bool = False,
) -> None:
    """Attach a :class:`~ctfm.data.transforms.dim.DimSpec` to all transforms in the ``module``'s pipeline.

    Args:
        module: Module of transforms to attach the dimension specification to.
        dim: :class:`~ctfm.data.transforms.dim.DimSpec` object to attach.
        replace_existing: Whether to replace the existing dimension specification if it is not :obj:`None`.
            Default is :obj:`False`.
    """

    for t in iter_ctfm_transforms(module):
        if t.has_dim() is False or (t.has_dim() and replace_existing):
            setattr(t, "dim", dim)


def transforms_to_device(
    module: NonBatchedTransform | Compose | Iterable[nn.Module] | nn.Module | None,
    device: torch.device,
) -> None:
    """Transform the module to the given device.

    Args:
        module: Module of transforms to transform to the given device.
        device: Device to transform the module to.
    """
    for t in iter_ctfm_transforms(module):
        t.to(device)
        setattr(t, "device", device)
