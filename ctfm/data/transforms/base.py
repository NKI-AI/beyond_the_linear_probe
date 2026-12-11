"""Base class for tensor-level transforms in CTFM."""

import contextlib
import inspect
import logging

import torch
from torch import nn

from ctfm.data.transforms.dim import DimSpec, get_dim_indices
from ctfm.type_aliases import TensorOrAnyDict
from ctfm.utils import derive_seed_from_string
from ctfm.utils import torch_temp_seed as temp_seed

__all__ = [
    "CTFMTransform",
    "NonBatchedTransform",
]


class CTFMTransform(nn.Module):
    """Base class for tensor-level transforms in CTFM.

    Args:
        keys: The keys to apply the transform to.
        dim: The dimension specification for this transform. Default is :obj:`None`.
            Can be set later with the :meth:`dim` setter.
            If :obj:`None`, the dimension specification will need to be set later with the :meth:`dim` setter.
        seed: Optional seed for random operations. Can be:
            - :obj:`None`: Use the default rng state (fully random)
            - :obj:`int`: Use a fixed seed for all samples (reproducible)
            - :obj:`"filename"`: Derive seed from filename fetched from sample dict (e.g., ``sample["filename"]``)
            Default is :obj:`None`.
        filename_key: The key in the sample dict to fetch the filename from. Only used when ``seed="filename"``.
            For batched samples, the value can be a single string or a list/tuple of strings (will use first).
            Default is :obj:`"filename"`.
    """

    def __init__(
        self,
        keys: str | list[str] | tuple[str, ...],
        dim: DimSpec | None = None,
        seed: int | str | None = None,
        filename_key: str = "filename",
    ) -> None:
        """Inits :class:`CTFMTransform`.

        Args:
            keys: The keys to apply the transform to.
            dim: The dimension specification for this transform. Default is :obj:`None`.
                Can be set later with the :meth:`dim` setter.
                If :obj:`None`, the dimension specification will need to be set later with the :meth:`dim` setter.
            seed: Optional seed for random operations. Can be:
                - :obj:`None`: Use the default rng state (fully random)
                - :obj:`int`: Use a fixed seed for all samples (reproducible)
                - :obj:`"filename"`: Derive seed from filename fetched from sample dict (e.g., ``sample["filename"]``)
                Default is :obj:`None`.
            filename_key: The key in the sample dict to fetch the filename from. Only used when ``seed="filename"``.
                For batched samples, the value can be a single string or a list/tuple of strings (concatenated for seed).
                Default is :obj:`"filename"`.
        """
        super().__init__()
        self._keys = list(keys) if isinstance(keys, (list, tuple)) else [keys]
        self._transform_name = self.__class__.__name__

        if dim is not None:
            # set by the dim when set_dim is called if dim is not None
            self._channels_dim: int | None = None
            self._temporal_dim: int | None = None
            self._spatial_dims: tuple[int, ...] | None = None
            self._spatial_ndims: int | None = None

        self.dim = dim

        # Validate seed parameter
        if seed is not None and not isinstance(seed, (int, str)):
            raise TypeError(f"[{self.transform_name}]: seed must be int, str, or None, got {type(seed)}")
        if isinstance(seed, str) and seed != "filename":
            raise ValueError(f'[{self.transform_name}]: seed string must be "filename", got "{seed}"')

        # Random rng setup
        self.seed = seed
        self.filename_key = filename_key
        self._rng = torch.Generator()

        self._device: torch.device | None = None
        self.logger = logging.getLogger(f"{self.__class__.__name__}")

    @property
    def keys(self) -> list[str]:
        """Get the keys to apply the transform to.

        Returns:
            The keys to apply the transform to.
        """
        return self._keys

    @property
    def rng(self) -> torch.Generator:
        """Get the random rng for this transform.

        Returns:
            The PyTorch rng used for random operations.
        """
        return self._rng

    def _get_seed_for_sample(self, sample: TensorOrAnyDict) -> int:
        """Get the appropriate seed for the current sample.

        Args:
            sample: The input sample dict. If sample contains batched data, the filename can be:
                - A single string (same for all items in batch)
                - A list/tuple of strings (one per batch item, will use first item for seeding)

        Returns:
            The seed to use. Fully random if seed is not an integer or "filename".
        """
        if isinstance(self.seed, int):
            return self.seed
        elif self.seed == "filename":
            # filename key is validated in _transform
            filename = sample[self.filename_key]

            # Assumes filename is a list/tuple/tensor of strings
            # Concatenate all filenames to create unique seed for this batch
            filename = "".join(str(f) for f in filename)
            return derive_seed_from_string(filename)
        else:
            # fully random
            return int(torch.randint(0, 2**31, (1,)).item())

    @contextlib.contextmanager
    def _seeded_context(self, sample: TensorOrAnyDict):
        """Context manager for potentially seeded random operations.

        If a seed is configured, temporarily seeds the rng. Otherwise, syncs with global random state.
        Also ensures the generator is on the correct device based on the sample tensors.

        Args:
            sample: The input sample dict (used to derive seed if needed).

        Yields:
            The rng to use for random operations.
        """
        seed = self._get_seed_for_sample(sample)

        with temp_seed(self.rng, seed):
            yield self.rng

    # ---- automatic discovery of auxiliary keys ----
    @property
    def aux_keys(self) -> list[str]:
        """Get the auxiliary keys for this transform.

        Auxiliary keys are keys that are not the target keys, but are needed for the transform.
        For example, a transform that needs the shape of the input tensor will use the auxiliary key "shape".

        Returns:
            The auxiliary keys for this transform.
        """
        req: list[str] = []
        for name, val in self.__dict__.items():
            # Skip filename_key attribute if seed is not set to "filename"
            if name == "filename_key" and self.seed != "filename":
                continue
            if (name.endswith("_key") or name.endswith("_keys")) and isinstance(val, str):
                req.append(val)
            elif name.endswith("_keys") and isinstance(val, (list, tuple)):
                req.extend([v for v in val if isinstance(v, str)])
        return [k for k in req if k not in self.keys]

    @property
    def dim(self) -> DimSpec | None:
        """Get the dimension specification for this transform.

        Returns:
            The dimension specification for this transform.
        """
        if self._dim is None:
            raise ValueError(
                f"{self.transform_name}: dim is not set. Call `dim` setter to set the dimension specification."
            )
        return self._dim

    @dim.setter
    def dim(self, dim: DimSpec | None) -> None:
        """Set the dimension specification for this transform.

        Args:
            dim: The dimension specification for this transform.
        """
        self._dim = dim
        if dim is not None:
            self._channels_dim, self._temporal_dim, self._spatial_dims = get_dim_indices(dim)
            self._spatial_ndims = dim.spatial_ndims

    def has_dim(self) -> bool:
        """Return True if the dimension specification has been set.

        Returns:
            True if the dimension specification has been set, False otherwise.
        """
        return self._dim is not None

    @property
    def transform_name(self) -> str:
        """Get the name of this transform.

        Returns:
            The name of this transform.
        """
        return self._transform_name

    @property
    def channels_dim(self) -> int | None:
        """Get the channel dimension for this transform.

        Returns:
            The channel dimension for this transform.
        """
        return self._channels_dim

    @channels_dim.setter
    def channels_dim(self, channels_dim: int) -> None:
        """Set the channel dimension for this transform.

        Args:
            channels_dim: The channel dimension for this transform.
        """
        self._channels_dim = channels_dim

    @property
    def temporal_dim(self) -> int | None:
        """Get the temporal dimension for this transform.

        Returns:
            The temporal dimension for this transform.
        """
        return self._temporal_dim

    @temporal_dim.setter
    def temporal_dim(self, temporal_dim: int) -> None:
        """Set the temporal dimension for this transform.

        Args:
            temporal_dim: The temporal dimension for this transform.
        """
        self._temporal_dim = temporal_dim

    @property
    def spatial_dims(self) -> tuple[int, ...]:
        """Get the spatial dimensions for this transform.

        Returns:
            The spatial dimensions for this transform.
        """
        if self._spatial_dims is None:
            raise ValueError(f"{self.transform_name}: spatial_dims is not set.")
        return self._spatial_dims

    @spatial_dims.setter
    def spatial_dims(self, spatial_dims: tuple[int, ...]) -> None:
        """Set the spatial dimensions for this transform.

        Args:
            spatial_dims: The spatial dimensions for this transform.
        """
        self._spatial_dims = spatial_dims

    @property
    def spatial_ndims(self) -> int:
        """Get the number of spatial dimensions for this transform.

        Returns:
            The number of spatial dimensions for this transform.
        """
        if self._spatial_ndims is None:
            raise ValueError(
                f"{self.transform_name}: spatial_ndims is not set. Call `dim` setter to set the dimension specification."
            )
        return self._spatial_ndims

    @spatial_ndims.setter
    def spatial_ndims(self, spatial_ndims: int) -> None:
        """Set the number of spatial dimensions for this transform.

        Args:
            spatial_ndims: The number of spatial dimensions for this transform.
        """
        self._spatial_ndims = spatial_ndims

    @property
    def device(self) -> torch.device:
        """Get the device for this transform.

        Returns:
            The device for this transform.
        """
        if self._device is None:
            raise ValueError(f"{self.transform_name}: device is not set.")
        return self._device

    @device.setter
    def device(self, device: torch.device) -> None:
        """Set the device for this transform.

        Args:
            device: The device for this transform.
        """
        self._device = device
        self._rng = torch.Generator(device=device)

    def _validate_batched_rank(self, x: torch.Tensor) -> None:
        """Validate the rank of the input tensor.

        Args:
            x: The input tensor to validate.

        Raises:
            ValueError: If the rank of the input tensor is not as expected.
        """
        if not self.has_dim():
            raise ValueError(
                f"{self.transform_name}: dim is not set. Call `dim` setter to set the dimension specification."
            )
        expected = 1 + self.spatial_ndims  # batch dim + spatial dims
        if self.dim.has_channels:
            expected += 1
        if self.dim.has_temporal:
            expected += 1
        if x.ndim != expected:
            raise ValueError(f"{self.transform_name}: expected rank {expected} (batched), got {x.ndim}.")

    def forward(self, sample: TensorOrAnyDict) -> TensorOrAnyDict:
        """Forward pass of :class:`CTFMTransform`.

        Args:
            sample: The input sample containing the keys with tensor values to apply the transform to.

        Returns:
            The input sample with the transformed tensor values in place.
        """
        # Validate target keys
        for k in self.keys:
            if k not in sample:
                raise KeyError(f"{self.transform_name}: missing key '{k}'")
            v = sample[k]
            if not isinstance(v, torch.Tensor):
                raise TypeError(f"{self.transform_name}: '{k}' must be a torch.Tensor.")
            self._validate_batched_rank(v)

        # Validate aux keys (existence only)
        for k in self.aux_keys:
            if k not in sample:
                raise KeyError(f"{self.transform_name}: missing auxiliary key '{k}'")

        # Apply transform with optional seeding
        with self._seeded_context(sample):
            return self._transform(sample)

    def _transform(self, sample: TensorOrAnyDict) -> TensorOrAnyDict:
        """Transform the input sample.

        Args:
            sample: The input sample containing the keys with tensor values to transform.

        Returns:
            The input sample with the transformed tensor values in place.
        """
        raise NotImplementedError("Subclasses must implement _transform().")

    def _ctor_kwargs(self) -> dict:
        """Collect constructor ``kwargs`` from the child class `__init__` (excluding keys/dim).

        Returns:
            A dictionary of constructor kwargs.
        """
        out = {}
        try:
            sig = inspect.signature(type(self).__init__)
        except (TypeError, ValueError):
            return out
        for name, _ in sig.parameters.items():
            if name in ("self", "keys", "dim"):
                continue
            # Only include if the child stored it as an attribute
            if hasattr(self, name):
                out[name] = getattr(self, name)
        return out

    def __str__(self) -> str:
        """Return a human-readable summary including child constructor kwargs."""

        def _fmt_value(v, max_len: int = 8) -> str:
            """Compact, readable formatting for constructor kwargs in __str__."""
            if isinstance(v, torch.Tensor):
                return f"Tensor(shape={tuple(v.shape)}, dtype={v.dtype})"
            if isinstance(v, (list, tuple)):
                if len(v) > max_len:
                    head = ", ".join(repr(x) for x in v[:max_len])
                    return f"[{head}, ...] (len={len(v)})" if isinstance(v, list) else f"({head}, ...) (len={len(v)})"
                return repr(v)
            if isinstance(v, dict):
                keys = list(v.keys())
                if len(keys) > max_len:
                    head = ", ".join(repr(k) for k in keys[:max_len])
                    return f"{{{head}, ...}} (len={len(keys)})"
                return repr(v)
            return repr(v)

        hdr = f"{self.__class__.__name__}("

        keys_line = f"keys={self._keys}"

        kwargs = self._ctor_kwargs()
        if kwargs:
            kv_lines = ", ".join(f"{k}={_fmt_value(v)}" for k, v in kwargs.items())
            kw_line = f"kwargs={{ {kv_lines} }}"
        else:
            kw_line = ""

        if self._dim is not None:
            dim_line = (
                f"dim={self._dim}, spatial_dims={self._spatial_dims}, channels_dim={self._channels_dim}, "
                f"temporal_dim={self._temporal_dim}, spatial_ndims={self._spatial_ndims}"
            )
        else:
            dim_line = "dim=Not Set"

        return hdr + keys_line + (", " + dim_line if dim_line else "") + (", " + kw_line if kw_line else "") + ")"

    def to(self, *args, **kwargs):
        """
        Extend nn.Module.to so that when the module is moved to a device,
        we also recreate the torch.Generator on that device.

        We only touch the generator when a device is explicitly provided
        (positional device / Tensor / kwargs['device']).

        Args:
            *args: Arguments passed to nn.Module.to().
            **kwargs: Keyword arguments passed to nn.Module.to().

        Returns:
            The transform moved to the specified device/dtype.
        """
        device = None

        # kwargs form: module.to(device=..., dtype=..., non_blocking=...)
        if "device" in kwargs and kwargs["device"] is not None:
            device = kwargs["device"]

        # positional forms:
        #   to(device)
        #   to(dtype)
        #   to(tensor)
        #   to(device, dtype, non_blocking=...)
        if device is None and len(args) >= 1:
            a0 = args[0]
            if torch.is_tensor(a0):
                device = a0.device
            elif isinstance(a0, (str, torch.device)):
                device = torch.device(a0)
            # if a0 is torch.dtype -> no device change

        # Let PyTorch do its normal thing first (move params/buffers etc.)
        out = super().to(*args, **kwargs)

        # Now handle generator device if applicable
        self.device = torch.device(device) if device is not None else torch.device("cpu")

        return out


class NonBatchedTransform(nn.Module):
    """Wrapper for applying batched transforms to unbatched samples.

    This will unsqueeze the tensors at the first dimension and then apply the inner transform,
    and then squeeze the tensors at the first dimension.

    This is useful for applying batch-level transforms to dataset-level samples.
    """

    def __init__(self, inner: CTFMTransform) -> None:
        """Inits :class:`NonBatchedTransform`.

        Args:
            inner: The inner transform to apply.
        """
        super().__init__()
        self.inner = inner

    def _keys(self) -> list[str]:
        """Get the keys to unsqueeze.

        This is the union of the keys and aux keys of the inner transform.

        Returns:
            The keys to unsqueeze.
        """
        return list(dict.fromkeys(self.inner.keys + self.inner.aux_keys))

    def forward(self, sample: TensorOrAnyDict) -> TensorOrAnyDict:
        """Forward pass of :class:`NonBatchedTransform`.

        Args:
            sample: The input sample containing the keys with tensor values to unsqueeze.

        Returns:
            The input sample with the unsqueezed tensor values in place.
        """
        out = sample
        touched: list[str] = []  # keys that were touched by the inner transform
        read_keys = self._keys()  # keys that the inner transform reads

        # Remember what existed before running inner (to detect new keys)
        pre_existing_keys = set(out.keys())

        # Unsqueeze batch dim on all tensor keys the inner reads
        for k in read_keys:
            v = out.get(k, None)
            if isinstance(v, torch.Tensor):
                out[k] = v.unsqueeze(0)
                touched.append(k)

        # Run inner (which validates batched rank for its target keys)
        out = self.inner(out)

        # Squeeze back the ones we touched
        for k in touched:
            v = out.get(k, None)
            if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] == 1:
                out[k] = v.squeeze(0)

        # Squeeze new tensor keys that start with a size-1 batch
        for k, v in list(out.items()):
            if k not in pre_existing_keys and isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] == 1:
                out[k] = v.squeeze(0)

        return out

    def __str__(self) -> str:
        """String representation of the transform.

        Returns:
            A string representation of the transform.
        """
        return f"{self.__class__.__name__}({self.inner})"

    def __repr__(self) -> str:
        """Return a string representation of the transform.

        Same as :meth:`__str__`.

        Returns:
            A string representation of the transform.
        """
        return self.__str__()
