"""Compose multiple transforms."""

import copy
from typing import Iterable

from torch import nn

from ctfm.type_aliases import TensorOrAnyDict

__all__ = ["Compose"]


class Compose(nn.Module):
    """Compose multiple transforms.

    Args:
        transforms: Iterable of transforms to compose.
        copy_input: Whether to copy the input before applying the transforms. Default is ``False``.
    """

    def __init__(self, transforms: Iterable[nn.Module], copy_input: bool = False) -> None:
        """Inits :class:`Compose`.

        Args:
            transforms: Iterable of transforms to compose.
            copy_input: Whether to copy the input before applying the transforms. Default is ``False``.
        """
        super().__init__()
        self.transforms = nn.ModuleList(transforms)
        self.copy_input = copy_input

        self._transform_name = self.__class__.__name__

    def forward(self, sample: TensorOrAnyDict) -> TensorOrAnyDict:
        """Apply the composed transforms to ``sample`` in order.

        Args:
            sample: Input sample dictionary.

        Returns:
            Transformed sample dictionary.
        """
        out = copy.deepcopy(sample) if self.copy_input else sample
        for t in self.transforms:
            out = t(out)
            if not isinstance(out, dict):
                raise TypeError(f"{t.__class__.__name__} must return a dict, got {type(out)}")
        return out

    def __str__(self) -> str:
        """Returns a string representation of :class:`Compose`.

        Returns:
            String representation.
        """
        header = f"{self._transform_name}(\n  transforms=[\n"
        body = "\n".join(f"    {t}," for t in self.transforms)
        footer = f"\n  ],\n  copy_input={self.copy_input}\n)"
        return header + body + footer

    def __repr__(self) -> str:
        """Returns a string representation of :class:`Compose`.

        Returns:
            String representation.
        """
        return self.__str__()
