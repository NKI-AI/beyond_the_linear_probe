"""Utility transforms for CTFM pipelines."""

from ctfm.data.transforms.base import CTFMTransform
from ctfm.data.transforms.dim import DimSpec
from ctfm.type_aliases import TensorOrAnyDict

__all__ = ["RemoveKey"]


class RemoveKey(CTFMTransform):
    """Remove one or more keys from the sample dictionary.

    Args:
        keys: Key or keys to remove from ``sample``.
        dim: Optional dimension spec. Unused but kept for API symmetry.
    """

    def __init__(self, keys: str | list[str] | tuple[str, ...], dim: DimSpec | None = None) -> None:
        super().__init__(keys=keys, dim=dim)

    def _transform(self, sample: TensorOrAnyDict) -> TensorOrAnyDict:
        """Delete target keys from the sample dictionary."""
        for key in self.keys:
            sample.pop(key, None)
        return sample
