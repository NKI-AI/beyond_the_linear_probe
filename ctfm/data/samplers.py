"""Data samplers and batch samplers for the CTFM framework."""

import itertools
import random
from typing import Iterator, Sized

import torch
from torch.utils.data import Dataset, Sampler

from ctfm.data.datasets import ConcatDataset
from ctfm.data.utils import validate_ctfm_dataset_integrity

__all__ = [
    "InfiniteGroupedBatchSampler",
    "InfiniteSampler",
    "SequentialBatchSampler",
    "SequentialSampler",
    "WeightedInfiniteSampler",
]


class InfiniteSampler(Sampler):
    """Infinite sampler that endlessly yields indices from a dataset.

    It supports optional shuffling and distributed support.

    Args:
        dataset: The dataset to sample from.
        shuffle: Whether to shuffle the indices before cycling. Default is ``True``.
        seed: Random seed for deterministic behavior. If None, the seed is set to the initial seed of the current process.
            Default is :obj:`None`.
        global_rank: Current process rank in distributed training. Default is ``0``.
        world_size: Total number of distributed processes. Default is ``1``.

    Yields:
        The index of the next sample in the dataset.

    Example:
        >>> from torch.utils.data import DataLoader
        >>> dataset = CustomDataset()
        >>> sampler = InfiniteSampler(dataset, shuffle=True, seed=123, global_rank=0, world_size=1)
        >>> loader = DataLoader(dataset, sampler=sampler, batch_size=4)
        >>> next(iter(loader))

    Note:
        This sampler already handles distributed behavior internally. Therefore, when using with
        :meth:`~lightning.fabric.fabric.Fabric.setup_dataloaders`, set
        ``use_distributed_sampler`` = :attr:`~InfiniteSampler._requires_fabric_setup` (which is ``False``).
    """

    _requires_fabric_setup = False
    """Whether this sampler requires Fabric to be setup."""

    def __init__(
        self, dataset: Dataset, shuffle: bool = True, seed: int | None = None, global_rank: int = 0, world_size: int = 1
    ) -> None:
        """Inits :class:`InfiniteSampler`.

        Args:
            dataset: The dataset to sample from.
            shuffle: Whether to shuffle the indices before cycling. Default is ``True``.
            seed: Random seed for deterministic behavior. If :obj:`None`, the seed is set to the initial seed
                of the current process. Default is :obj:`None`.
            global_rank: Current process rank in distributed training. Default is ``0``.
            world_size: Total number of distributed processes. Default is ``1``.
        """
        super().__init__()

        self.dataset = dataset
        if not isinstance(dataset, Sized):
            raise TypeError(
                f"Dataset {type(dataset)} must have __len__ method to be used with {self.__class__.__name__}"
            )
        self.size = len(dataset)
        self.shuffle = shuffle
        self.seed = seed if seed is not None else torch.initial_seed()
        self.rank = global_rank
        self.world_size = world_size

    def __iter__(self) -> Iterator[int]:
        """Iterate indefinitely over dataset indices, optionally shuffled and partitioned per rank.

        If ``shuffle=True``, each iteration shuffles indices globally, then distributes them across ranks. If
        ``shuffle=False``, each rank is assigned a static chunk of indices, repeated in a loop.

        Yields:
            The index of the next sample.
        """
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.rank)

        while True:
            if self.shuffle:
                indices = torch.randperm(self.size, generator=generator).tolist()
                yield from itertools.islice(indices, self.rank, None, self.world_size)
            else:
                # Contiguous chunk per rank
                chunk_size = self.size // self.world_size
                remainder = self.size % self.world_size
                start = self.rank * chunk_size + min(self.rank, remainder)
                end = start + chunk_size + (1 if self.rank < remainder else 0)
                indices = list(range(start, end))
                yield from itertools.cycle(indices)

    def __len__(self) -> int:
        """Returns the length of the dataset.

        This is a placeholder to satisfy PyTorch requirements.

        Returns:
            The length of the dataset.
        """
        # PyTorch requires this to be defined, but it won't be used meaningfully
        return 2**31


class WeightedInfiniteSampler(Sampler):
    """Infinite sampler over multiple datasets using a weighted strategy, each with its own InfiniteSampler.

    This is useful when combining multiple datasets and controlling their relative sampling frequency during training.

    Args:
        datasets: A list of datasets or a :class:`ctfm.data.datasets.ConcatDataset`.
        weights: Sampling probability per dataset. If :obj:`None`, datasets are sampled uniformly.
        shuffle: Whether to shuffle indices within each dataset. Default is ``True``.
        seed: Random seed for reproducibility. If :obj:`None`, the seed is set to the initial seed of the current process.
            Default is :obj:`None`.
        global_rank: Current process rank in distributed training. Default is ``0``.
        world_size: Total number of distributed processes. Default is ``1``.

    Yields:
        Global index in the :class:`ctfm.data.datasets.ConcatDataset`.

    Example:
        >>> ds1 = DatasetA()
        >>> ds2 = DatasetB()
        >>> concat = torch.utils.data.ConcatDataset([ds1, ds2])
        >>> sampler = WeightedInfiniteSampler(concat, weights=[0.7, 0.3])
        >>> loader = DataLoader(concat, sampler=sampler, batch_size=8)
        >>> next(iter(loader))

    Note:
        This sampler already handles distributed behavior internally. Therefore, when using with
        :meth:`~lightning.fabric.fabric.Fabric.setup_dataloaders`, set
        ``use_distributed_sampler`` = :attr:`~WeightedInfiniteSampler._requires_fabric_setup` (which is ``False``).
    """

    # This is to use for fabric.setup_dataloader(..., use_distributed_sampler=sampler._requires_fabric_setup)
    # since the distributed behavior is already handled by the sampler
    _requires_fabric_setup = False

    def __init__(
        self,
        datasets: list[Dataset] | ConcatDataset | Dataset,
        weights: list[float] | None = None,
        shuffle: bool = True,
        seed: int | None = None,
        global_rank: int = 0,
        world_size: int = 1,
    ) -> None:
        """Inits :class:`WeightedInfiniteSampler`.

        Args:
            datasets: A list of datasets or a :class:`ctfm.data.datasets.ConcatDataset`.
            weights: Sampling probability per dataset. If :obj:`None`, datasets are sampled uniformly.
            shuffle: Whether to shuffle indices within each dataset. Default is ``True``.
            seed: Random seed for reproducibility. If :obj:`None`, the seed is set to the initial seed of the current process.
                Default is :obj:`None`.
            global_rank: Current process rank in distributed training. Default is ``0``.
            world_size: Total number of distributed processes. Default is ``1``.
        """
        super().__init__()

        if isinstance(datasets, ConcatDataset):
            self.datasets = datasets.datasets
        elif isinstance(datasets, list):
            self.datasets = datasets
        else:
            self.datasets = [datasets]

        self.shuffle = shuffle
        self.seed = seed if seed is not None else torch.initial_seed()
        self.rank = global_rank
        self.world_size = world_size
        self.rng = random.Random(self.seed + self.rank)

        if weights is not None:
            if len(weights) != len(self.datasets):
                raise ValueError("Number of weights must match number of datasets.")
            self.weights = weights
        else:
            self.weights = [1.0 / len(self.datasets)] * len(self.datasets)

        self.offsets = []
        offset = 0
        for d in self.datasets:
            self.offsets.append(offset)
            if not isinstance(d, Sized):
                raise TypeError(f"Dataset {type(d)} must be Sized to be used with {self.__class__.__name__}.")
            offset += len(d)

        self.samplers = [
            iter(
                InfiniteSampler(
                    dataset=d,
                    shuffle=self.shuffle,
                    seed=self.seed,
                    global_rank=self.rank,
                    world_size=self.world_size,
                )
            )
            for d in self.datasets
        ]

    def __iter__(self) -> Iterator[int]:
        """Iterate indefinitely by sampling dataset indices proportionally to the specified weights.

        Each call selects one dataset using the sampling weights, draws an index using that dataset's
        :class:`~InfiniteSampler`, and returns the corresponding global index in a
        :class:`ctfm.data.datasets.ConcatDataset`.


        Yields:
            The index of the next sample.
        """
        while True:
            dataset_idx = self.rng.choices(range(len(self.datasets)), weights=self.weights, k=1)[0]
            local_idx = next(self.samplers[dataset_idx])
            global_idx = self.offsets[dataset_idx] + local_idx
            yield global_idx

    def __len__(self) -> int:
        """Returns the length of the dataset.

        This is a placeholder to satisfy PyTorch requirements.

        Returns:
            The length of the dataset.
        """
        # PyTorch requires this to be defined, but it won't be used meaningfully
        return 2**31


class InfiniteGroupedBatchSampler(Sampler[list[int]]):
    """Infinite batch sampler that yields batches from a single dataset at a time, using an InfiniteSampler per dataset.

    This sampler is useful in cases where batches should not mix examples from different datasets.

    Args:
        datasets: List of datasets or a :class:`ctfm.data.datasets.ConcatDataset`.
        batch_size: Number of samples per batch.
        shuffle: Whether to shuffle within each dataset. Default is ``True``.
        seed: Random seed. If :obj:`None`, the seed is set to the initial seed of the current process.
            Default is :obj:`None`.
        global_rank: Current process rank in distributed training. Default is ``0``.
        world_size: Total number of distributed processes. Default is ``1``.
        sampling_weights: Probability of selecting each dataset for batch sampling. Uniform by default.
            Default is :obj:`None`.

    Yields:
        List of global indices forming a batch from a single dataset.

    Example:
        >>> ds1 = DatasetA()
        >>> ds2 = DatasetB()
        >>> sampler = InfiniteGroupedBatchSampler([ds1, ds2], batch_size=4, sampling_weights=[0.8, 0.2])
        >>> loader = DataLoader(ConcatDataset([ds1, ds2]), batch_sampler=sampler)
        >>> next(iter(loader))

    Note:
        This sampler already handles distributed behavior internally. Therefore, when using with
        :meth:`~lightning.fabric.fabric.Fabric.setup_dataloaders`, set
        ``use_distributed_sampler`` = :attr:`~InfiniteGroupedBatchSampler._requires_fabric_setup` (which is ``False``).
    """

    _requires_fabric_setup = False

    def __init__(
        self,
        datasets: list[Dataset] | ConcatDataset,
        batch_size: int,
        shuffle: bool = True,
        seed: int | None = None,
        global_rank: int = 0,
        world_size: int = 1,
        sampling_weights: list[float] | None = None,
    ) -> None:
        """Inits :class:`InfiniteGroupedBatchSampler`.

        Args:
            datasets: List of datasets or a :class:`ctfm.data.datasets.ConcatDataset`.
            batch_size: Number of samples per batch.
            shuffle: Whether to shuffle within each dataset. Default is ``True``.
            seed: Random seed. If :obj:`None`, the seed is set to the initial seed of the current process.
                Default is :obj:`None`.
            global_rank: Current process rank in distributed training. Default is ``0``.
            world_size: Total number of distributed processes. Default is ``1``.
            sampling_weights: Probability of selecting each dataset for batch sampling. Uniform by default.
                Default is :obj:`None`.
        """
        super().__init__()

        if isinstance(datasets, ConcatDataset):
            self.datasets = datasets.datasets
        else:
            self.datasets = datasets

        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed or torch.initial_seed()
        self.rank = global_rank
        self.world_size = world_size

        # Precompute the global offset for each sub-dataset
        self.offsets = []
        offset = 0
        for d in self.datasets:
            self.offsets.append(offset)
            if not isinstance(d, Sized):
                raise TypeError(f"Dataset {type(d)} must be Sized to be used with InfiniteGroupedBatchSampler")
            offset += len(d)

        # Create a distributed InfiniteSampler per dataset
        self.samplers = [
            iter(
                InfiniteSampler(
                    dataset=d,
                    shuffle=self.shuffle,
                    seed=self.seed,
                    global_rank=self.rank,
                    world_size=self.world_size,
                )
            )
            for d in self.datasets
        ]

        # Determine dataset selection strategy
        if sampling_weights is None:
            self.sampling_weights = [1.0 / len(self.datasets)] * len(self.datasets)
        else:
            if len(sampling_weights) != len(self.datasets):
                raise ValueError("Number of weights must match number of datasets.")
            self.sampling_weights = sampling_weights

        self.dataset_selector = random.Random(self.seed + self.rank)

    def __iter__(self) -> Iterator[list[int]]:
        """Yield batches composed entirely of indices from a single dataset.

        For each batch a dataset is selected using ``sampling_weights``, a full batch of ``batch_size``
        indices is drawn using that dataset's :class:`~InfiniteSampler` and the indices are converted to global indices
        in a :class:`~ctfm.data.datasets.ConcatDataset`.

        Yields:
            A list of indices corresponding to one dataset, all from the same distribution.
        """
        while True:
            # Select a dataset index according to weights
            dataset_idx = self.dataset_selector.choices(range(len(self.datasets)), weights=self.sampling_weights, k=1)[
                0
            ]

            # Fetch batch_size indices from the selected sampler
            sampler = self.samplers[dataset_idx]
            batch_local = [next(sampler) for _ in range(self.batch_size)]

            # Convert local indices to global ones in the ConcatDataset
            offset = self.offsets[dataset_idx]
            batch_global = [offset + idx for idx in batch_local]

            yield batch_global

    def __len__(self) -> int:
        """Returns the length of the dataset.

        This is a placeholder to satisfy PyTorch requirements.

        Returns:
            The length of the dataset.
        """
        # PyTorch requires this to be defined, but it won't be used meaningfully
        return 2**31


class SequentialSampler(Sampler):
    """Sequential sampler that assigns entire volumes to a single process (rank) and
    iterates through their slices in order.

    Args:
        dataset: A dataset where :attr:`~ctfm.data.datasets.CTFMDataset._volume_indices`
            (:meth:`~ctfm.data.datasets.CTFMDataset.volume_indices`)
            is defined, mapping volume names to (start, end) indices.
        global_rank: Current process rank in distributed training. Default is ``0``.
        world_size: Total number of distributed processes. Default is ``1``.

    Example:
        >>> from torch.utils.data import DataLoader
        >>> dataset = DatasetA()
        >>> sampler = SequentialSampler(dataset, global_rank=0, world_size=2)
        >>> loader = DataLoader(dataset, sampler=sampler, batch_size=4)
        >>> next(iter(loader))

    Note:
        This sampler already handles distributed behavior internally. Therefore, when using with
        :meth:`~lightning.fabric.fabric.Fabric.setup_dataloaders`, set
        ``use_distributed_sampler`` = :attr:`~SequentialSampler._requires_fabric_setup` (which is ``False``).
    """

    _requires_fabric_setup = False

    def __init__(self, dataset: Dataset, global_rank: int = 0, world_size: int = 1) -> None:
        """Inits :class:`SequentialSampler`.

        Args:
            dataset: A dataset where :attr:`~ctfm.data.datasets.CTFMDataset._volume_indices`
                (:meth:`~ctfm.data.datasets.CTFMDataset.volume_indices`)
                is defined, mapping volume names to (start, end) indices.
            global_rank: Current process rank in distributed training. Default is ``0``.
            world_size: Total number of distributed processes. Default is ``1``.
        """
        super().__init__()
        validate_ctfm_dataset_integrity(dataset)
        # Ignore type errosr since we already validated the dataset

        self.dataset = dataset
        self.rank = global_rank
        self.world_size = world_size

        # Assign volumes to this rank in a round-robin fashion
        all_filenames = list(self.dataset.volume_indices.keys())
        if len(all_filenames) < self.world_size:
            raise ValueError(
                f"Number of volumes ({len(all_filenames)}) is less than the number of processes ({self.world_size}). "
                "This will result in some processes not receiving any volumes. "
                "Please increase the number of volumes or decrease the number of processes."
            )
        self.filenames = all_filenames[self.rank :: self.world_size]

        # Flatten into list of sample indices
        self.indices = []
        for filename in self.filenames:
            start, end = self.dataset.volume_indices[filename]
            self.indices.extend(range(start, end))

    def __iter__(self) -> Iterator[int]:
        """Yield indices from the assigned volumes.

        Yields:
            The index of the next sample.
        """
        return iter(self.indices)

    def __len__(self) -> int:
        """Returns the number of indices.

        Returns:
            The number of indices.
        """
        return len(self.indices)


class SequentialBatchSampler(Sampler[list[int]]):
    """Batch sampler that yields sequential batches of slices from assigned volumes.

    This sampler ensures that each batch only includes samples with the same volume/filename.

    Args:
        dataset: A dataset where :attr:`~ctfm.data.datasets.CTFMDataset._volume_indices`
            (:meth:`~ctfm.data.datasets.CTFMDataset.volume_indices`)
            is defined, mapping volume names to (start, end) indices.
            If not defined, an error will be raised.
        batch_size: Number of slices per batch.
        global_rank: Current process rank in distributed training. Default is ``0``.
        world_size: Total number of distributed processes. Default is ``1``.

    Example:
        >>> from torch.utils.data import DataLoader
        >>> dataset = DatasetA()
        >>> sampler = SequentialBatchSampler(dataset, batch_size=batch_size, global_rank=global_rank, world_size=world_size)
        >>> loader = DataLoader(dataset, batch_sampler=sampler)
        >>> next(iter(loader))

    Note:
        This sampler already handles distributed behavior internally. Therefore, when using with
        :meth:`~lightning.fabric.fabric.Fabric.setup_dataloaders`, set
        ``use_distributed_sampler`` = :attr:`~SequentialBatchSampler._requires_fabric_setup` (which is ``False``).
    """

    _requires_fabric_setup = False

    def __init__(self, dataset: Dataset, batch_size: int, global_rank: int = 0, world_size: int = 1) -> None:
        """Inits :class:`SequentialBatchSampler`.

        Args:
            dataset: A dataset where :attr:`~ctfm.data.datasets.CTFMDataset._volume_indices`
                (:meth:`~ctfm.data.datasets.CTFMDataset.volume_indices`)
                is defined, mapping volume names to (start, end) indices.
                If not defined, an error will be raised.
            batch_size: Number of slices per batch.
            global_rank: Current process rank in distributed training. Default is ``0``.
            world_size: Total number of distributed processes. Default is ``1``.
        """
        super().__init__()

        if isinstance(dataset, ConcatDataset):
            raise TypeError(
                f"{self.__class__.__name__} does not support ConcatDataset. "
                "Please pass individual Dataset instances instead."
            )
        validate_ctfm_dataset_integrity(dataset)

        self.dataset = dataset

        self.batch_size = batch_size
        self.rank = global_rank
        self.world_size = world_size

        # Ignore type error since we already validated the dataset
        all_filenames = list(self.dataset.volume_indices.keys())
        if len(all_filenames) < self.world_size:
            raise ValueError(
                f"Number of volumes ({len(all_filenames)}) is less than the number of processes ({self.world_size}). "
                "This will result in some processes not receiving any volumes. "
                "Please increase the number of volumes or decrease the number of processes."
            )
        self.filenames = all_filenames[self.rank :: self.world_size]

    def __iter__(self) -> Iterator[list[int]]:
        """Yield batches of indices from the assigned volumes.

        For each batch a list of indices is drawn from the assigned volumes and the indices are converted
        to global indices in a :class:`~ctfm.data.datasets.ConcatDataset`.

        Yields:
            A list of indices corresponding to one volume, all from the same distribution.
        """
        for vol in self.filenames:
            start, end = self.dataset.volume_indices[vol]
            volume_indices = list(range(start, end))

            for i in range(0, len(volume_indices), self.batch_size):
                yield volume_indices[i : i + self.batch_size]

    def __len__(self) -> int:
        """Returns the number of batches.

        Returns:
            The number of batches.
        """
        total_batches = 0
        for vol in self.filenames:
            start, end = self.dataset.volume_indices[vol]
            vol_len = end - start
            total_batches += (vol_len + self.batch_size - 1) // self.batch_size
        return total_batches
