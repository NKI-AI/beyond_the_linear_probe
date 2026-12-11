"""Types of dataloaders for the CTFM framework."""

from ctfm.type_aliases import CTFMEnum

__all__ = ["DataLoaderType"]


class DataLoaderType(CTFMEnum):
    """Types of dataloader for CTFM framework."""

    DATALOADER = "dataloader"
    """The base dataloader."""
    ACCELERATED_DATALOADER = "accelerated_dataloader"
    """The accelerated dataloader."""
