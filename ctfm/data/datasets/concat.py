"""Concat dataset for the CTFM framework."""

from typing import Any

from torch.utils.data import ConcatDataset as _ConcatDataset
from torch.utils.data import Dataset


class ConcatDataset(_ConcatDataset):
    """Extension of torch.utils.data.ConcatDataset that remembers the original datasets
    and optionally associates a name or identifier with each.

    Useful when you want to track which original dataset each sample came from.

    Args:
        datasets: The list of datasets to concatenate.
        names: The list of names to associate with each dataset. If not provided,
            the names will be ``"dataset_0"``, ``"dataset_1"``, etc. Needs to be same length as the number
            of datasets.
    """

    def __init__(self, datasets: list[Dataset], names: list[str] | None = None) -> None:
        """Inits :class:`ConcatDataset`.

        Args:
            datasets: The list of datasets to concatenate.
            names: The list of names to associate with each dataset. If not provided,
                the names will be ``"dataset_0"``, ``"dataset_1"``, etc. Needs to be same length as the number
                of datasets.
        """
        super().__init__(datasets)
        self.datasets = datasets
        if names:
            self.names = names
        elif not any(getattr(ds, "text_description", None) for ds in datasets):
            self.names = [getattr(ds, "text_description", f"dataset_{i}") for i, ds in enumerate(datasets)]
        else:
            self.names = [f"dataset_{i}" for i in range(len(datasets))]
        assert len(self.datasets) == len(self.names), "Each dataset must have a corresponding name."

    def __getitem__(self, idx: int) -> Any:
        """Gets an item from the dataset.

        Args:
            idx: The index to get the item for.

        Returns:
            The item at the given index.
        """
        sample = super().__getitem__(idx)
        dataset_idx = self._find_dataset_index(idx)
        if isinstance(sample, dict):
            sample = sample.copy()
            sample["source_dataset"] = self.names[dataset_idx]
        elif isinstance(sample, tuple):
            sample = sample + (self.names[dataset_idx],)
        elif isinstance(sample, list):
            sample = sample + [self.names[dataset_idx]]
        else:
            sample = (sample, self.names[dataset_idx])
        return sample

    def _find_dataset_index(self, idx: int) -> int:
        """Finds the index of the dataset that the index falls into.

        Args:
            idx: The index to find the dataset for.

        Returns:
            The index of the dataset that the index falls into.
        """
        dataset_idx = self.cumulative_sizes.index(next(c for c in self.cumulative_sizes if idx < c))
        return dataset_idx

    def __str__(self) -> str:
        """Returns a string representation of the dataset.

        Returns:
            A string representation of the dataset.
        """
        lines = ["ConcatDataset("]
        for name, dataset in zip(self.names, self.datasets):
            lines.append(f"  {name}: {dataset}")
        lines.append(")")
        return "\n".join(lines)

    def __repr__(self) -> str:
        """Returns a string representation of the dataset.

        Returns:
            A string representation of the dataset.
        """
        return self.__str__()
