"""Tensor utilities for the CTFM framework."""

import functools
from typing import KeysView, Literal

import torch


def dict_to_device(
    data: dict[str, torch.Tensor],
    device: torch.device | str | None,
    keys: list | tuple | KeysView | None = None,
) -> dict:
    """Copy tensor-valued dictionary to device.

    Only :class:`torch.Tensor` items are copied to the device.

    Args:
        data: Dictionary to copy to device.
        device: Device to copy to.
        keys: Subselection of keys to copy.

    Returns:
        Dictionary at the new device.
    """
    if keys is None:
        keys = data.keys()
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in data.items() if k in keys}


def detach_dict(data: dict[str, torch.Tensor], keys: list | tuple | KeysView | None = None) -> dict:
    """Return a detached copy of a dictionary. Only :class:`torch.Tensor` items are detached.

    Args:
        data: Dictionary to detach.
        keys: Subselection of keys to detach.

    Returns:
        Detached dictionary.
    """
    if keys is None:
        keys = data.keys()
    return {k: v.detach() for k, v in data.items() if k in keys if isinstance(v, torch.Tensor)}


def reduce_list_of_dicts(
    data: list[dict[str, torch.Tensor]], mode: Literal["average", "sum"] = "average", divisor: float | None = None
) -> dict[str, torch.Tensor]:
    """Reduce a list of dictionaries mapping keys to Tensors.

    Args:
        data: List of dictionaries to reduce.
        mode: Which reduction mode, average reduces the dictionary, sum just adds while average computes the average.
            Default is ``"average"``.
        divisor: If given, values are divided by this factor. Default is :obj:`None`.

    Returns:
        Reduced dictionary.

    Examples:
        >>> data = [
        ...     {"a": torch.tensor([1, 2, 3]), "b": torch.tensor([4, 5, 6])},
        ...     {"a": torch.tensor([4, 5, 6]), "b": torch.tensor([7, 8, 9])},
        ... ]
        >>> reduce_list_of_dicts(data, mode="average")
        {"a": torch.tensor([2.5, 3.5, 4.5]), "b": torch.tensor([5.5, 6.5, 7.5])}

        >>> data = [
        ...     {"a": torch.tensor([1, 2, 3]), "b": torch.tensor([4, 5, 6])},
        ...     {"a": torch.tensor([4, 5, 6]), "b": torch.tensor([7, 8, 9])},
        ... ]
        >>> reduce_list_of_dicts(data, mode="sum")
        {"a": torch.tensor([5, 7, 9]), "b": torch.tensor([11, 13, 15])}
    """
    if not data:
        return {}

    if mode not in ["average", "sum"]:
        raise ValueError("Reduction can only be `sum` or `average`.")

    if not divisor:
        divisor = 1.0

    result_dict = {k: torch.zeros_like(v) for k, v in data[0].items()}

    for elem in data:
        result_dict = {k: result_dict[k] + v for k, v in elem.items()}

    if mode == "average":
        divisor *= len(data)

    return {k: v / divisor for k, v in result_dict.items()}


def merge_list_of_dicts(list_of_dicts: list[dict]) -> dict:
    """A list of dictionaries is merged into one dictionary.

    Args:
        list_of_dicts: List of dictionaries to merge.

    Returns:
        Merged dictionary.

    Example:
        >>> data = [{"a": torch.tensor([1, 2, 3]), "b": torch.tensor([4, 5, 6])}, {"c": torch.tensor([7, 8, 9])}]
        >>> merge_list_of_dicts(data)
        {"a": torch.tensor([1, 2, 3]), "b": torch.tensor([4, 5, 6]), "c": torch.tensor([7, 8, 9])}
    """
    if not list_of_dicts:
        return {}

    return functools.reduce(lambda a, b: {**dict(a), **dict(b)}, list_of_dicts)


def pad_and_stack(tensors: list[torch.Tensor], pad_value: float = 0.0) -> torch.Tensor:
    """Pad tensors to the largest spatial dimensions and stack them.

    Each tensor is right/bottom-padded so that the last two dimensions match the
    maximum height and width across the list, then all tensors are stacked along
    a new leading dimension.

    Args:
        tensors: List of tensors with at least 2 dimensions. All tensors must
            agree on every dimension except the last two (H, W).
        pad_value: Value used for padding. Default is ``0.0``.

    Returns:
        Stacked tensor with shape ``(N, ..., max_H, max_W)``.
    """
    max_h = max(t.shape[-2] for t in tensors)
    max_w = max(t.shape[-1] for t in tensors)
    return torch.stack(
        [torch.nn.functional.pad(t, (0, max_w - t.shape[-1], 0, max_h - t.shape[-2]), value=pad_value) for t in tensors]
    )


def to_float(x: torch.Tensor | float) -> float | torch.Tensor:
    """Convert a tensor or scalar to a float.

    Args:
        x: Tensor or scalar to convert to float.

    Returns:
         Detached, ready-to-log metric.
    """
    if isinstance(x, torch.Tensor):
        return float(x.detach().cpu().item())
    return float(x)
