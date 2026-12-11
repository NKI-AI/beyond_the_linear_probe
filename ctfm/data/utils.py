"""Utility functions for validating CTFM dataset integrity."""

from collections import OrderedDict
from collections.abc import Sized

from torch.utils.data import ConcatDataset, Dataset

__all__ = ["validate_ctfm_dataset_integrity", "validate_data_attr", "validate_volume_indices_attr"]


def validate_volume_indices_attr(dataset: Dataset) -> None:
    """Validate that a dataset has proper volume-wise indexing for sequential sampling.

    Args:
        dataset: The dataset to validate. Must define a ``volume_indices`` property.

    Raises:
        TypeError: If :meth:`~ctfm.data.datasets.CTFMDataset.volume_indices` is missing or incorrectly typed.
        ValueError: If volume index ranges are invalid, overlapping, or out of bounds.
    """

    if isinstance(dataset, ConcatDataset):
        raise TypeError(
            "`volume_indices` does not make sense for ConcatDataset. "
            "Use individual CTFMDataset instances instead."
        )

    if not hasattr(dataset, "volume_indices"):
        raise AttributeError("Dataset must have a 'volume_indices' property.")

    volume_indices = dataset.volume_indices

    if not isinstance(volume_indices, OrderedDict):
        raise TypeError(f"'volume_indices' must be an OrderedDict but got {type(volume_indices)}")

    if not isinstance(dataset, Sized):
        raise TypeError("Dataset must have __len__ method")

    total_len = len(dataset)
    seen_indices: set[int] = set()

    for volname, indices in volume_indices.items():
        if not isinstance(indices, tuple) or len(indices) != 2:
            raise ValueError(f"Volume '{volname}' has invalid indices: {indices}. Expected tuple of length 2.")

        start, end = indices

        if not isinstance(start, int) or not isinstance(end, int):
            raise ValueError(f"Volume '{volname}' has non-integer indices: ({start}, {end})")

        if not (0 <= start < end <= total_len):
            raise ValueError(
                f"Volume '{volname}' has an out-of-bounds or invalid index range: ({start}, {end}), "
                f"but dataset length is {total_len}"
            )
        # Check for overlap with other volumes
        overlap = set(range(start, end)) & seen_indices
        if overlap:
            raise ValueError(f"Volume '{volname}' has overlapping indices with other volumes: {sorted(overlap)}")
        seen_indices.update(range(start, end))


def validate_data_attr(dataset: Dataset) -> None:
    """Validate that a dataset has a proper ``data`` attribute for sequential sampling.

    Args:
        dataset: The dataset to validate. Must define a ``data`` attribute.

    Raises:
        AttributeError: If ``data`` is missing or incorrectly typed.
        TypeError: If ``data`` is not a list.
        ValueError: If ``data`` is empty or contains invalid items.
    """
    if isinstance(dataset, ConcatDataset):
        raise TypeError(
            "`_data` does not make sense for ConcatDataset. " "Use individual CTFMDataset instances instead."
        )

    if not hasattr(dataset, "data"):
        raise AttributeError("Dataset must define a `data` attribute in __init__.")
    data = dataset.data  # deliberate AttributeError if removed later
    if not isinstance(data, list):
        raise TypeError(f"`data` must be a list but got {type(data)}")
    if not data:
        raise ValueError("`data` must be non-empty.")
    for _, item in enumerate(data):
        if not (
            isinstance(item, tuple)
            and len(item) == 3
            and isinstance(item[0], str)
            and isinstance(item[1], int)
            and isinstance(item[2], int)
        ):
            raise TypeError(f"`data` must be a list of (str, int, int) tuples.")


def validate_ctfm_dataset_integrity(
    dataset: Dataset,
) -> None:
    """Validate CTFM dataset invariants: ``_data`` schema and ``volume_indices`` consistency.

    This is convinience to ensure that the dataset is valid for distributed sequential sampling.

    Args:
        dataset: The dataset to validate.
    """
    if hasattr(dataset, "_require_volume_indices") and dataset._require_volume_indices:
        validate_volume_indices_attr(dataset)
    if hasattr(dataset, "_require_data") and dataset._require_data:
        validate_data_attr(dataset)
