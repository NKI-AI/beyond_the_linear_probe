"""Tuple utilities."""

from typing import Any, Sequence

__all__ = ["as_tuple", "broadcast_tuple"]


def as_tuple(x: Any) -> tuple:
    """Convert a single value or a sequence to a tuple.

    Args:
        x: The value or sequence to convert to a tuple.

    Returns:
        The converted tuple.
    """
    return tuple(x) if isinstance(x, (list, tuple)) else (x,)


def broadcast_tuple(x: int | Sequence[int] | None, ndim: int) -> tuple[int, ...] | None:
    """Broadcast a single value or a sequence to a tuple of the same length as the spatial dimension.

    Args:
        x: The value or sequence to broadcast.
        ndim: The dimension to broadcast to.

    Returns:
        The broadcasted tuple.
    """
    if x is None:
        return None
    if isinstance(x, int):
        return (x,) * ndim
    x = as_tuple(x)
    if len(x) != ndim:
        raise ValueError(f"tuple length {len(x)} != ndim {ndim}")
    return x
