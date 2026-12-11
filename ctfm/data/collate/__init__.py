"""Collate functions for the data loader for the CTFM framework."""

from ctfm.data.collate.base import CollateFn
from ctfm.data.collate.list_collate import ListCollateFn

__all__ = [
    "CollateFn",
    "ListCollateFn",
]
