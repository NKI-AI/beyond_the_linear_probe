"""Base dataset class for the CTFM framework."""

import functools
import inspect
from collections import OrderedDict
from typing import Any, Callable

from torch.utils.data import Dataset

from ctfm.data.transforms.base import CTFMTransform, NonBatchedTransform
from ctfm.data.transforms.compose import Compose
from ctfm.data.transforms.dim import DimSpec
from ctfm.data.transforms.utils import attach_dim_to_transforms
from ctfm.data.utils import validate_ctfm_dataset_integrity
from ctfm.type_aliases import PathLikeStr


class CTFMDataset(Dataset[Any]):
    """CTFM base dataset.

    This is the base class for all CTFM datasets containing the common functionality and expected properties.

    Args:
        data_root: Root directory of the dataset. Default is :obj:`None`.
        requires_data_root: Whether the dataset requires a data root. Default is ``False``.
        text_description: Description of the dataset. Default is :obj:`None`.
        transform: Transform or list of transforms to apply to the dataset in :meth:`__getitem__`.
            Default is :obj:`None`.

    Note:
        - The child class must implement the ``data`` and ``volume_indices`` properties.
        - The ``data`` property must be a list of tuples ``(filename, slice_idx, volume_idx)``.
        - The ``volume_indices`` property must be an OrderedDict of ``{filename: (start_idx, end_idx)}``.
        - Datasets without ``data`` and ``volume_indices`` properties will likely not be compatible with the CTFM
          framework. For instance, all BatchSamplers will not work with such datasets.
    """

    # Child classes can override if they should be allowed to be empty
    _require_data: bool = True
    """Whether the dataset requires a data property. Default is ``True``."""
    _require_volume_indices: bool = True
    """Whether the dataset requires a volume_indices property. Default is ``True``."""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        r"""Hook that wraps every subclass's ``__init__`` to run post-init validation.

        This ensures :func:`~ctfm.data.utils.validate_ctfm_dataset_integrity` is called after
        every dataset subclass has finished initializing, without requiring
        subclasses to explicitly call ``super().__init__()``.

        Args:
            \*\*kwargs: ``__init__`` keyword arguments.

        Note:
            This preserves the original constructor's signature and docstring for Sphinx,
            while guaranteeing that :func:`~ctfm.data.utils.validate_ctfm_dataset_integrity` runs
            **after** the subclass has fully initialized, without requiring the subclass
            to call :meth:`super().__init__()`.
        """
        super().__init_subclass__(**kwargs)

        orig_init = cls.__init__

        # Avoid double wrapping when multiple layers of subclasses exist
        if getattr(orig_init, "__wrapped__", None) is not None:
            return

        @functools.wraps(orig_init)  # preserves docstring and metadata
        def wrapped_init(self, *args: Any, **kw: Any) -> None:
            # Run the original constructor
            orig_init(self, *args, **kw)

            # Run validation unless explicitly disabled
            if getattr(cls, "validate_on_init", True):
                validate_ctfm_dataset_integrity(self)

        # Restore original signature so Sphinx sees the right constructor params
        try:
            setattr(wrapped_init, "__signature__", inspect.signature(orig_init))
        except (TypeError, ValueError):
            pass

        wrapped_init.__wrapped__ = orig_init  # idempotence marker
        setattr(cls, "__init__", wrapped_init)  # swap in our wrapper

    def __init__(
        self,
        data_root: PathLikeStr | None = None,
        requires_data_root: bool = False,
        text_description: str | None = None,
        transform: Callable | CTFMTransform | list[Callable] | list[CTFMTransform] | None = None,
    ) -> None:
        """Inits :class:`CTFMDataset`.

        Args:
            data_root: Root directory of the dataset. Default is :obj:`None`.
            requires_data_root: Whether the dataset requires a data root. Default is ``False``.
            text_description: Description of the dataset. Default is :obj:`None`.
            transform: Optional transform pipeline, list of tensor transforms per key, or dict mapping sample key to
                list of tensor transforms. Default is :obj:`None`.
        """
        if requires_data_root and data_root is None:
            raise ValueError(f"Passing `data_root` is required for {self.__class__.__name__}")
        self.data_root = data_root
        if text_description is None:
            self.text_description = self.__class__.__name__
        else:
            self.text_description = text_description

        self._data: list[tuple[str, int, int]] = []  # (filename, slice_idx, volume_idx)
        self._volume_indices: OrderedDict[str, tuple[int, int]] = OrderedDict()  # {filename: (start_idx, end_idx)}

        if transform:
            # Filter to ensure we only wrap CTFMTransform instances
            if isinstance(transform, list):
                transforms_list = [NonBatchedTransform(t) for t in transform if isinstance(t, CTFMTransform)]
            else:
                transforms_list = [NonBatchedTransform(transform)] if isinstance(transform, CTFMTransform) else []
            self.transform = Compose(transforms_list) if transforms_list else None
            # useful for passing the dimension specification to the transform
            self._dim: DimSpec | None = None
        else:
            self.transform = None

    @property
    def data(self) -> list[tuple[str, int, int]]:
        """Get the data.

        Returns:
            Data.
        """
        if not self._data:
            raise ValueError(
                "The child class must implement the data property consisting of a list of tuples "
                "(filename, slice_idx, volume_idx)."
            )
        return self._data

    @property
    def volume_indices(self) -> OrderedDict[str, tuple[int, int]]:
        """Get the volume indices.

        Returns:
            Volume indices.
        """
        if not self._volume_indices:
            raise ValueError(
                "The child class must implement the volume_indices property consisting of a dictionary "
                "{filename: (start_idx, end_idx)}."
            )
        return self._volume_indices

    @property
    def volume_boundaries(self) -> list[int]:
        """Get the volume boundaries.

        Returns:
            Volume boundaries.
        """
        if not self._volume_indices:
            raise ValueError(
                "The child class must implement the volume_indices property consisting of a dictionary "
                "{filename: (start_idx, end_idx)} to get the volume boundaries."
            )
        return [0] + [end_idx for _, (_, end_idx) in self.volume_indices.items()]

    @property
    def dim(self) -> DimSpec | None:
        """Get the dimension specification for this dataset.

        Returns:
            The dimension specification for this dataset.
        """
        if self._dim is None:
            raise ValueError(
                f"{self.__class__.__name__}: dim is not set. Call `dim` setter to set the dimension specification."
            )
        return self._dim

    @dim.setter
    def dim(self, dim: DimSpec) -> None:
        """Set the dimension specification for this dataset."""
        self._dim = dim

    def attach_dim_to_transforms(self, dim: DimSpec) -> None:
        """Attach the dataset's dimension specification to all transforms in the dataset's pipeline.

        If the transform already has a dimension specification, it will not be replaced with the dataset's dimension specification.

        Args:
            dim: :class:`~ctfm.data.transforms.dim.DimSpec` object to attach.
        """
        attach_dim_to_transforms(self.transform, dim, replace_existing=False)

    def __getitem__(self, index: int) -> Any:
        """Get an item from the dataset.

        This method must be implemented by the child class.

        Args:
            idx: Index of the item to get.

        Returns:
            Item at the given index.
        """
        sample = self.data[index]
        if self.transform:
            sample = self.transform(sample)
        return sample

    def __len__(self) -> int:
        """Get the length of the dataset.

        This method must be implemented by the child class.

        Returns:
            Length of the dataset.
        """
        if not self._data:
            raise ValueError("The child class must implement the `__len__` method when no `self._data` is populated.")
        return len(self.data)

    def __str__(self) -> str:
        """Returns a string representation of the dataset.

        Returns:
            A string representation of the dataset.
        """
        lines = [
            f"{(self.__class__.__name__)}(",
        ]
        for key, value in self.__dict__.items():
            if key not in ["_data", "_volume_indices"]:
                lines.append(f"  {key}: {value},")
        lines.append(")")
        return "\n".join(lines)

    def __repr__(self) -> str:
        """Returns a string representation of the dataset.

        Returns:
            A string representation of the dataset.
        """
        return self.__str__()
