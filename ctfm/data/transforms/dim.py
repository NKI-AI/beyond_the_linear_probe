"""Dimension specification for the CTFM framework."""

from dataclasses import dataclass


@dataclass(frozen=True)
class DimSpec:
    """Specification of the dimensions of a batched tensor.


    Convention is

        :math:`[B][C?][T?][S...]` where:
        - :math:`B` is batch (always present)
        - :math:`C` is channels optional
        - :math:`T` is temporal/parametric optional
        - :math:`\\ast S` are spatial dimensions

    Args:
        spatial_ndims: Number of spatial dimensions.
        has_channels: Whether a channel (:math:`C`) dimension exists per sample. Default is :obj:`False`.
        has_temporal: Whether a temporal/parametric (:math:`T`) dimension exists per sample. Default is :obj:`False`.
    """

    spatial_ndims: int
    """Number of spatial dimensions."""
    has_channels: bool = False
    """Whether a channel (:math:`C`) dimension exists per sample. Default is :obj:`False`."""
    has_temporal: bool = False
    """Whether a temporal/parametric (:math:`T`) dimension exists per sample. Default is :obj:`False`."""


def get_dim_indices(dim: DimSpec) -> tuple[int | None, int | None, tuple[int, ...]]:
    """Return (:math:`C`, :math:`T`, :math:`\\ast S`) representing the channel, temporal, and spatial dimension indices
    for a batched tensor.

    Args:
        dim: The dimension specification.

    Returns:
        The channel, temporal, and spatial dimension indices as (:math:`C`, :math:`T`, :math:`\\ast S`).

    Raises:
        ValueError: If the dimension specification is invalid.

    Example:
        >>> dim = DimSpec(spatial_ndims=2, has_channels=True, has_temporal=False)
        >>> get_dim_indices(dim)
        (1, None, (2, 3))
    """
    current_dim = 1  # after batch
    channels_dim = current_dim if dim.has_channels else None
    if dim.has_channels:
        current_dim += 1
    temporal_dim = current_dim if dim.has_temporal else None
    if dim.has_temporal:
        current_dim += 1
    spatial_dims = tuple(range(current_dim, current_dim + dim.spatial_ndims))
    return channels_dim, temporal_dim, spatial_dims
