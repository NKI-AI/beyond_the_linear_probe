"""Base dataloader for the CTFM framework."""

import logging
from typing import Any, Callable, Iterable

from torch.utils.data import DataLoader as TorchDataLoader
from torch.utils.data import Dataset

from ctfm.data.samplers import Sampler

logger = logging.getLogger(__name__)


class DataLoader:
    """Generic dataloader that works with any device type.

    This class wraps the :class:`torch.utils.data.DataLoader` class when called.

    Args:
        batch_size: The batch size. Default is ``1``.
        num_workers: The number of workers. Default is ``0``.
        pin_memory: Whether to pin memory. Default is ``False``.
        collate_fn: The collate function for batching the data. Default is :obj:`None`.
        prefetch_factor: The prefetch factor (number of batches loaded in advance by each worker). Default is :obj:`None`.

    Example:
        >>> dataloader = DataLoader(batch_size=16, num_workers=4, collate_fn=collate_fn, prefetch_factor=2,
            pin_memory=True)
        >>> dataloader(dataset, sampler=sampler, batch_sampler=batch_sampler)
    """

    def __init__(
        self,
        batch_size: int | None = 1,
        num_workers: int = 0,
        pin_memory: bool = False,
        collate_fn: Callable[..., Any] | None = None,
        prefetch_factor: int | None = None,
    ) -> None:
        """Inits :class:`DataLoader`.

        Args:
            batch_size: The batch size. Default is ``1``.
            num_workers: The number of workers. Default is ``0``.
            pin_memory: Whether to pin memory. Default is ``False``.
            collate_fn: The collate function for batching the data. Default is :obj:`None`.
            prefetch_factor: The prefetch factor (number of batches loaded in advance by each worker).
                Default is `None`.
        """
        self._batch_size = batch_size
        self._num_workers = num_workers
        self._pin_memory = pin_memory
        self._collate_fn = collate_fn
        self._prefetch_factor = prefetch_factor

    @property
    def batch_size(self) -> int | None:
        """The batch size.

        Returns:
            The batch size.
        """
        return self._batch_size

    @property
    def num_workers(self) -> int:
        """The number of workers.

        Returns:
            The number of workers.
        """
        return self._num_workers

    @property
    def pin_memory(self) -> bool:
        """The pin memory flag.

        Returns:
            The pin memory flag.
        """
        return self._pin_memory

    @property
    def collate_fn(self) -> Callable[..., Any] | None:
        """The collate function.

        Returns:
            The collate function.
        """
        return self._collate_fn

    @property
    def prefetch_factor(self) -> int | None:
        """The prefetch factor.

        Returns:
            The prefetch factor.
        """
        return self._prefetch_factor

    def __call__(
        self,
        dataset: Dataset,
        sampler: Sampler | Iterable | None = None,
        batch_sampler: Sampler[list] | Iterable[list] | None = None,
    ) -> TorchDataLoader:
        """Wraps the :class:`torch.utils.data.DataLoader` class when called.

        Note:
            If ``batch_sampler`` is provided, ``batch_size`` and ``sampler`` are ignored.

        Args:
            dataset: The dataset to load.
            sampler: The sampler for the dataset. Default is :obj:`None`.
            batch_sampler: The batch sampler for the dataset. Default is :obj:`None`.

        Returns:
            The dataloader.
        """
        collate_fn = self.collate_fn

        logger_msg = (
            f"Initializing dataloader {self.__class__.__name__} with collate_fn={collate_fn.__class__.__name__}, "
            f"num_workers={self.num_workers}, pin_memory={self.pin_memory}, "
        )

        if batch_sampler is not None:
            if sampler is not None:
                logger.warning(
                    "`batch_sampler` provided but `sampler` is also provided; ignoring `batch_size` and `sampler`."
                )
            logger.info(logger_msg + f"batch_sampler={batch_sampler.__class__.__name__}")
            return TorchDataLoader(
                dataset=dataset,
                batch_size=1,
                num_workers=self.num_workers,
                sampler=None,
                batch_sampler=batch_sampler,
                collate_fn=collate_fn,
                pin_memory=self.pin_memory,
            )
        else:
            logger.info(logger_msg + f"sampler={sampler.__class__.__name__}, batch_size={self.batch_size}")
            return TorchDataLoader(
                dataset=dataset,
                batch_size=self.batch_size,
                num_workers=self.num_workers,
                sampler=sampler,
                batch_sampler=None,
                collate_fn=collate_fn,
                pin_memory=self.pin_memory,
            )
