"""Intensity transforms for the CTFM framework."""

import torch
from kornia.filters import filter3d, gaussian_blur2d
from kornia.filters.kernels import get_gaussian_kernel3d

from ctfm.data.transforms.base import CTFMTransform
from ctfm.data.transforms.dim import DimSpec
from ctfm.data.transforms.functionals.intensity import (
    add_gaussian_noise,
    add_rician_noise,
    apply_gibbs_filter,
    clip_values,
    compute_percentile_tensor,
    generate_polynomial_bias_field,
    minmax_normalize,
    normalize,
    zscore_normalize,
)
from ctfm.data.transforms.utils import (
    make_channel_broadcastable,
    sample_dim_indices,
    validate_params,
)
from ctfm.type_aliases import TensorOrAnyDict

__all__ = [
    "ApplyScalingFactor",
    "ComputeScalingFactor",
    "FixedMinMaxNormalizer",
    "MinMaxNormalizer",
    "Normalize",
    "PercentileClipper",
    "ScaleIntensityRange",
    "RandomAdjustContrast",
    "RandomBiasField",
    "RandomGaussianNoise",
    "RandomGaussianSharpen",
    "RandomGaussianSmooth",
    "RandomGibbsNoise",
    "RandomRicianNoise",
    "RandomScaleIntensity",
    "RandomScaleIntensityFixedMean",
    "RandomStdShiftIntensity",
    "ValueClipper",
    "ZScoreNormalizer",
]


class ValueClipper(CTFMTransform):
    """Clamp values to [min_val, max_val] elementwise.

    Args:
        keys: Key or keys to apply the transform to. If a list, the transform will be applied to each key.
        min_val: Minimum value to clamp to. Default is :obj:`0.0`.
        max_val: Maximum value to clamp to. Default is :obj:`1.0`.
        dim: The dimension specification for this transform. Default is :obj:`None`.
            Can be set later with the :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
            If :obj:`None`, the dimension specification will need to be set later with the
            :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.

    Raises:
        ValueError: If ``min_val`` is greater than ``max_val``.
    """

    def __init__(
        self,
        keys: str | list[str] | tuple[str, ...],
        min_val: float | list[float] | tuple[float, ...] = 0.0,
        max_val: float | list[float] | tuple[float, ...] = 1.0,
        dim: DimSpec | None = None,
    ) -> None:
        """Inits :class:`ValueClipper`.

        Args:
            keys: Key or keys to apply the transform to. If a list, the transform will be applied to each key.
            min_val: Minimum value to clamp to. If a single value is provided, the same value will be used for all keys.
                If a list, this is expected to be of the same length as the number of keys. Default is :obj:`0.0`.
            max_val: Maximum value to clamp to. If a single value is provided, the same value will be used for all keys.
                If a list, this is expected to be of the same length as the number of keys. Default is :obj:`1.0`.
            dim: The dimension specification for this transform. Default is :obj:`None`.
                Can be set later with the :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
                If :obj:`None`, the dimension specification will need to be set later
                with the :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
        """
        super().__init__(keys=keys, dim=dim)
        self.min_val = min_val if isinstance(min_val, (list, tuple)) else [min_val] * len(self._keys)
        self.max_val = max_val if isinstance(max_val, (list, tuple)) else [max_val] * len(self._keys)
        if len(self.min_val) != len(self._keys) or len(self.max_val) != len(self._keys):
            raise ValueError(
                f"Length of `min_val` and `max_val` must be the same as the number of keys "
                f"but got {len(self.min_val)} and {len(self.max_val)} for {len(self._keys)} keys."
            )

    def _transform(self, sample: TensorOrAnyDict) -> TensorOrAnyDict:
        """Transform pass of :class:`ValueClipper`.

        Args:
            sample: The input sample containing the keys with tensor values to clip.

        Returns:
            The input sample with the clipped tensor values in place.
        """
        for key, min_val, max_val in zip(self._keys, self.min_val, self.max_val):
            sample[key] = clip_values(sample[key], min_val, max_val)
        return sample


class MinMaxNormalizer(CTFMTransform):
    """Normalize tensor to ``[0, 1]`` per-sample, optionally per axial slice.

    Args:
        keys: Key or keys to apply the transform to.
        per_slice: If ``True``, normalise each depth slice (first spatial axis)
            independently — i.e. min/max are computed over ``(C, H, W)`` for
            each ``d`` position rather than over the full ``(C, D, H, W)``
            volume.  This removes scanner-to-scanner brightness variation along
            the Z axis and is the mode used by the v6/v7 reference pipeline.
            Default ``False`` (whole-volume normalisation).
        dim: The dimension specification for this transform. Default is :obj:`None`.
            Can be set later with the :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
    """

    def __init__(
        self,
        keys: str | list[str] | tuple[str, ...],
        per_slice: bool = False,
        dim: DimSpec | None = None,
    ) -> None:
        super().__init__(keys=keys, dim=dim)
        self.per_slice = bool(per_slice)

    def _transform(self, sample: TensorOrAnyDict) -> TensorOrAnyDict:
        for key in self.keys:
            x = sample[key]
            if self.per_slice and self.spatial_ndims >= 1:
                # Reduce over everything except batch (0) and the first spatial
                # dim (depth).  spatial_dims[0] is the D axis in (B,C,D,H,W).
                depth_dim = self.spatial_dims[0]
                reduce_dims = tuple(d for d in range(1, x.ndim) if d != depth_dim)
            else:
                reduce_dims = sample_dim_indices(
                    x=x,
                    spatial_ndims=self.spatial_ndims,
                    has_channels=self.dim.has_channels,
                    has_temporal=self.dim.has_temporal,
                )
            sample[key] = minmax_normalize(x=x, reduce_dims=reduce_dims)
        return sample


class ScaleIntensityRange(CTFMTransform):
    """Scale intensities from ``[a_min, a_max]`` to ``[b_min, b_max]``.

    This follows MONAI's ``ScaleIntensityRange`` behavior:
    1) linear map to ``[0, 1]`` using ``a_min/a_max``
    2) optional linear map to target range when both ``b_min`` and ``b_max`` are provided
    3) optional clipping
    """

    def __init__(
        self,
        keys: str | list[str] | tuple[str, ...],
        a_min: float,
        a_max: float,
        b_min: float | None = 0.0,
        b_max: float | None = 1.0,
        clip: bool = False,
        dim: DimSpec | None = None,
    ) -> None:
        super().__init__(keys=keys, dim=dim)
        self.a_min = float(a_min)
        self.a_max = float(a_max)
        self.b_min = None if b_min is None else float(b_min)
        self.b_max = None if b_max is None else float(b_max)
        self.clip = bool(clip)

    def _transform(self, sample: TensorOrAnyDict) -> TensorOrAnyDict:
        if self.a_max - self.a_min == 0.0:
            raise ValueError("ScaleIntensityRange requires a_max != a_min.")

        for key in self.keys:
            x = sample[key].float()
            x = (x - self.a_min) / (self.a_max - self.a_min)
            if self.b_min is not None and self.b_max is not None:
                x = x * (self.b_max - self.b_min) + self.b_min
            if self.clip:
                low = self.b_min if self.b_min is not None else float("-inf")
                high = self.b_max if self.b_max is not None else float("inf")
                x = torch.clamp(x, min=low, max=high)
            sample[key] = x
        return sample


class Normalize(CTFMTransform):
    """Standardize a single tensor with given mean and std.

    For batch-first layout :math:`[B][C?][T?][S_1 \\ldots S_k]`, applies

    .. math::
        x \\leftarrow \\frac{x - \\mu}{\\sigma + \\epsilon}

    Args:
        keys: Single key to normalize in the sample dict (string only).
        mean: Scalar or per-channel vector (shape :math:`(C,)`).
        std: Scalar or per-channel vector (shape :math:`(C,)`).
        dim: The dimension specification for this transform. Default is :obj:`None`.
            Can be set later with the :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
            If :obj:`None`, the dimension specification will need to be set later with the
            :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
    """

    _mean_buf: torch.Tensor
    _std_buf: torch.Tensor

    def __init__(
        self,
        keys: str | list[str] | tuple[str, ...],
        mean: float | list[float] | tuple[float, ...],
        std: float | list[float] | tuple[float, ...],
        dim: DimSpec | None = None,
    ) -> None:
        """Inits :class:`Normalize`.

        Args:
            keys: Single key to normalize in the sample dict (string only).
            mean: Scalar or per-channel vector (shape :math:`(C,)`).
            std: Scalar or per-channel vector (shape :math:`(C,)`).
            dim: The dimension specification for this transform. Default is :obj:`None`.
                Can be set later with the :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
                If :obj:`None`, the dim will need to be set later with the
                :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
        """
        super().__init__(keys=keys, dim=dim)

        # --- enforce single-key transform ---
        if len(self.keys) != 1:
            raise ValueError(
                f"{self.__class__.__name__}: expected exactly one key, got {self.keys}"
                f"but got {len(self.keys)} keys."
                f"Use multiple {self.__class__.__name__} transforms instead for each key."
            )
        self._key = self.keys[0]

        self.mean = mean
        self.std = std

        # --- store params as buffers ---
        self.register_buffer(f"_mean_buf", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer(f"_std_buf", torch.as_tensor(std, dtype=torch.float32))

        if self._mean_buf.ndim > 1 or self._std_buf.ndim > 1:
            raise ValueError(
                f"{self.__class__.__name__}: mean/std must be scalar or 1D (C,), "
                f"got mean={tuple(self._mean_buf.shape)}, std={tuple(self._std_buf.shape)}"
            )

    def _transform(self, sample: TensorOrAnyDict) -> TensorOrAnyDict:
        """Transform pass of :class:`Normalize`.

        Args:
            sample: The input sample containing the keys with tensor values to normalize.

        Returns:
            The input sample with the normalized tensor values in place.
        """
        x = sample[self._key]

        if self.dim.has_channels:
            if self.channels_dim is None:
                raise ValueError("has_channels=True but channels_dim is None")
            num_channels = x.shape[self.channels_dim]
            if self._mean_buf.shape[0] not in [1, num_channels]:
                raise ValueError(
                    f"{self.__class__.__name__}: mean must be scalar or length-C, "
                    f"got {self._mean_buf.shape[0]} for {num_channels} channels."
                )
            if self._std_buf.shape[0] not in [1, num_channels]:
                raise ValueError(
                    f"{self.__class__.__name__}: std must be scalar or length-C, "
                    f"got {self._std_buf.shape[0]} for {num_channels} channels."
                )
        else:
            if self._mean_buf.shape[0] != 1:
                raise ValueError(
                    f"{self.__class__.__name__}: mean must be scalar when has_channels=False, "
                    f"got {self._mean_buf.shape[0]}."
                )
            if self._std_buf.shape[0] != 1:
                raise ValueError(
                    f"{self.__class__.__name__}: std must be scalar when has_channels=False, "
                    f"got {self._std_buf.shape[0]}."
                )

        mean = make_channel_broadcastable(
            param=self._mean_buf,
            x=x,
            spatial_ndims=self.spatial_ndims,
            has_channels=self.dim.has_channels,
            has_temporal=self.dim.has_temporal,
        )
        std = make_channel_broadcastable(
            param=self._std_buf,
            x=x,
            spatial_ndims=self.spatial_ndims,
            has_channels=self.dim.has_channels,
            has_temporal=self.dim.has_temporal,
        )

        sample[self._key] = normalize(x=x, mean=mean, std=std)
        return sample


class PercentileClipper(CTFMTransform):
    """Clip values above a given percentile per-sample (over channel+spatial).

    Args:
        keys: Key or keys to apply the transform to. If a list, the transform will be applied to each key.
        percentile: Percentile threshold (0-100) above which values are clipped.
        per_channel: Whether to clip per-channel. Default is ``False``.
        dim: The dimension specification for this transform. Default is :obj:`None`.
            Can be set later with the :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
            If :obj:`None`, the dimension specification will need to be set later with the
            :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.

    Raises:
        ValueError: If ``per_channel`` is True and the transform ``dim`` does not have channels
            (``has_channels`` is False).
    """

    def __init__(
        self,
        keys: str | list[str] | tuple[str, ...],
        percentile: float,
        per_channel: bool = False,
        dim: DimSpec | None = None,
    ) -> None:
        """Inits :class:`PercentileClipper`.

        Args:
            keys: Key or keys to apply the transform to. If a list, the transform will be applied to each key.
            percentile: Percentile threshold (0-100) above which values are clipped.
            per_channel: Whether to clip per-channel. Default is ``False``.
            dim: The dimension specification for this transform. Default is :obj:`None`.
                Can be set later with the :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
                If :obj:`None`, the dim will need to be set later with the
                :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
        """
        super().__init__(keys=keys, dim=dim)
        self.percentile = percentile / 100.0
        self.per_channel = per_channel

    def _transform(self, sample: TensorOrAnyDict) -> TensorOrAnyDict:
        """Transform pass of :class:`PercentileClipper`.

        Args:
            sample: The input sample containing the keys with tensor values to clip.

        Returns:
            The input sample with the clipped tensor values in place.
        """
        if self.per_channel and not self.dim.has_channels:
            raise ValueError("Per-channel percentile clipping requires sample to have channels.")

        for key in self.keys:
            x = sample[key]
            q = compute_percentile_tensor(
                x=x,
                percentile=self.percentile,
                per_channel=self.per_channel,
                channels_dim=self.channels_dim,
                spatial_dims=self.spatial_dims,
                magnitude=False,
            )
            sample[key] = torch.minimum(x, q)
        return sample


class ZScoreNormalizer(CTFMTransform):
    """Normalize a tensor by subtracting the mean and dividing by the standard deviation.

    For batch-first layout :math:`[B][C?][T?][S_1 \\ldots S_k]`, applies

    .. math::
        x \\leftarrow \\frac{x - \\mu}{\\sigma + \\epsilon}

    Args:
        keys: Key or keys to apply the transform to. If a list, the transform will be applied to each key.
        dim: The dimension specification for this transform. Default is :obj:`None`.
            Can be set later with the :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
            If :obj:`None`, the dimension specification will need to be set later with the
            :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.

    """

    def __init__(
        self,
        keys: str | list[str] | tuple[str, ...],
        store_mean_std: bool = False,
        dim: DimSpec | None = None,
    ) -> None:
        """Inits :class:`ZScoreNormalizer`.

        Args:
            keys: Key or keys to apply the transform to. If a list, the transform will be applied to each key.
            dim: The dimension specification for this transform. Default is :obj:`None`.
                Can be set later with the :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
                If :obj:`None`, the dimension specification will need to be set later with the
                :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
        """
        super().__init__(keys=keys, dim=dim)
        self.store_mean_std = store_mean_std

    def _transform(self, sample: TensorOrAnyDict) -> TensorOrAnyDict:
        """Transform pass of :class:`ZScoreNormalizer`.

        Args:
            sample: The input sample containing the keys with tensor values to normalize.

        Returns:
            The input sample with the normalized tensor values in place.
        """
        for key in self.keys:
            x = sample[key]
            reduce_dims = sample_dim_indices(
                x=x,
                spatial_ndims=self.spatial_ndims,
                has_channels=self.dim.has_channels,
                has_temporal=self.dim.has_temporal,
            )
            if self.store_mean_std:
                sample[key], sample[f"{key}_mean"], sample[f"{key}_std"] = zscore_normalize(
                    x=x, reduce_dims=reduce_dims, return_mean_std=self.store_mean_std
                )
            else:
                sample[key] = zscore_normalize(x=x, reduce_dims=reduce_dims)
        return sample


class ComputeScalingFactor(CTFMTransform):
    r"""Compute a per-sample (optionally per-channel) scaling factor from tensor magnitude.

    For each key in ``keys``, let :math:`x` have batch-first layout
    :math:`[B][C?][T?][S_1, \ldots, S_k]`, and define :math:`y = |x|`.
    The transform computes a scaling factor :math:`s` along all sample dimensions
    (optionally preserving the channel dimension), and stores it under
    ``f"{key}_scaling_factor"`` with a broadcastable shape.

    **Case A — per-sample (``per_channel=False``):**

    Reduced dimensions:
        :math:`\{C?\} \cup \{T?\} \cup \{S_1, \ldots, S_k\}`

    For each :math:`b \in [0, B)`, the scaling factor is computed as:

    .. math::

        s_b =
        \begin{cases}
            \mathrm{quantile}(\mathrm{vec}(y_b), q), & \text{if } q \in [0, 1] \\
            \max(\mathrm{vec}(y_b)), & \text{if } q = \text{None}
        \end{cases}

    The result is reshaped to a broadcastable tensor of shape:

    .. math::

        [B, 1^{(C?)}, 1^{(T?)}, \underbrace{1, \ldots, 1}_{k}]

    **Case B — per-channel (``per_channel=True`` and channels present):**

    Reduced dimensions:
        :math:`\{T?\} \cup \{S_1, \ldots, S_k\}` (channel is *not* reduced)

    For each :math:`b \in [0, B)` and :math:`c \in [0, C)`, the scaling factor is computed as:

    .. math::

        s_{b,c} =
        \begin{cases}
            \mathrm{quantile}(\mathrm{vec}(y_{b,c}), q), & \text{if } q \in [0, 1] \\
            \max(\mathrm{vec}(y_{b,c})), & \text{if } q = \text{None}
        \end{cases}

    The result is reshaped to a broadcastable tensor of shape:

    .. math::

        [B, C, 1^{(T?)}, \underbrace{1, \ldots, 1}_{k}]

    Here, :math:`q` is the percentile as a fraction in :math:`[0, 1]`, derived from the input
    ``percentile`` given in :math:`[0, 100]`. When ``percentile=None``, the transform computes
    the elementwise maximum of :math:`|x|`.

    Args:
        keys:
            Key or keys to apply the transform to.
        percentile:
            Percentile in ``[0, 100]``; if ``None``, uses the maximum instead. Default is ``99``.
        per_channel:
            Whether to compute scaling factors per-channel (requires ``has_channels=True``).
        dim: The dimension specification for this transform. Default is :obj:`None`.
            Can be set later with the :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
            If :obj:`None`, the dimension specification will need to be set later with the
            :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
    """

    def __init__(
        self,
        keys: str | list[str] | tuple[str, ...],
        percentile: float | None = 99.0,
        per_channel: bool = False,
        dim: DimSpec | None = None,
    ) -> None:
        """Inits :class:`ComputeScalingFactor`.

        Args:
            keys: Key or keys to apply the transform to.
            percentile: Percentile in ``[0, 100]``; if ``None``, use max. Default is ``99``.
            per_channel: Whether to compute the scaling factor per-channel. Default is ``False``.
            dim: The dimension specification for this transform. Default is :obj:`None`.
                Can be set later with the :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
                If :obj:`None`, the dimension specification will need to be set later with the
                :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
        """
        super().__init__(keys=keys, dim=dim)
        if percentile is not None:
            if not (0.0 <= float(percentile) <= 100.0):
                raise ValueError(f"{self.__class__.__name__}: percentile must be in [0, 100], got {percentile}.")
            self._q = float(percentile) / 100.0
        else:
            self._q = None
        self.per_channel = per_channel

    def _transform(self, sample: TensorOrAnyDict) -> TensorOrAnyDict:
        """Transform pass of :class:`ComputeScalingFactor`.

        Args:
            sample: The input sample containing the keys with tensor values to compute the scaling factor.

        Returns:
            The input sample with the computed scaling factor in place.
        """
        if self.per_channel and not self.dim.has_channels:
            raise ValueError("Per-channel scaling factor computation requires sample to have channels.")

        for key in self.keys:
            x = sample[key]
            scale = compute_percentile_tensor(
                x=x,
                percentile=self._q,
                per_channel=self.per_channel,
                channels_dim=self.channels_dim,
                spatial_dims=self.spatial_dims,
                magnitude=True,
            )
            sample[f"{key}_scaling_factor"] = scale
        return sample


class ApplyScalingFactor(CTFMTransform):
    """Apply a precomputed scaling factor to normalize one or more tensors.

    This transform divides each target tensor by a broadcasted scaling factor
    stored under ``scaling_factor_key``. The scaling factor is typically produced
    by a prior transform such as :class:`ComputeScalingFactor`.

    Let :math:`x` have batch-first layout :math:`[B][C?][T?][S_1 \\ldots S_k]`.
    The scaling factor tensor :math:`s` is expected to have shape :math:`[B]`
    or be broadcastable to :math:`x`.

    Args:
        keys: Keys to normalize in the input sample.
        scaling_factor_key: Key name in ``sample`` containing the scaling factor. Default is ``"scaling_factor"``.
        dim: The dimension specification for this transform. Default is :obj:`None`.
            Can be set later with the :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
            If :obj:`None`, the dimension specification will need to be set later with the
            :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
    """

    def __init__(
        self,
        keys: str | list[str] | tuple[str, ...],
        scaling_factor_key: str = "scaling_factor",
        dim: DimSpec | None = None,
    ) -> None:
        """Inits :class:`ApplyScalingFactor`.

        Args:
            keys: Keys to normalize in the input sample.
            scaling_factor_key: Key name in ``sample`` containing the scaling factor.
            dim: The dimension specification for this transform. Default is :obj:`None`.
                Can be set later with the :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
                If :obj:`None`, the dimension specification will need to be set later with the
                :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
        """
        super().__init__(keys=keys, dim=dim)
        self.scaling_factor_key = scaling_factor_key

    def _transform(self, sample: TensorOrAnyDict) -> TensorOrAnyDict:
        """Transform pass of :class:`ApplyScalingFactor`.

        Args:
            sample: The input sample containing the keys with tensor values to normalize.

        Returns:
            The input sample with the normalized tensor values in place.
        """

        scale = sample[self.scaling_factor_key]

        for key in self.keys:
            x = sample[key]
            try:
                # Let PyTorch broadcasting handle all valid shapes
                sample[key] = x / scale.to(dtype=x.dtype, device=x.device)
            except RuntimeError as e:
                raise RuntimeError(
                    f"{self.transform_name}: scaling factor shape {tuple(scale.shape)} "
                    f"is not broadcastable to {key} with shape {tuple(x.shape)}"
                ) from e

        return sample


class FixedMinMaxNormalizer(CTFMTransform):
    """Normalize values to [0, 1] using fixed min and max.

    Args:
        keys: Key or keys to apply the transform to. If a list, the transform will be applied to each key.
        min_val: Minimum value(s) used for normalization. Scalar or length-C for per-channel. Default is :obj:`-1024.0`.
        max_val: Maximum value(s) used for normalization. Scalar or length-C for per-channel. Default is :obj:`3072.0`.
        dim: The dimension specification for this transform. Default is :obj:`None`.
            Can be set later with the :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
            If :obj:`None`, the dim will need to be set later with the
            :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
    """

    _min_buf: torch.Tensor
    _max_buf: torch.Tensor

    def __init__(
        self,
        keys: str | list[str] | tuple[str, ...],
        min_val: float | list[float] | tuple[float, ...] = -1024.0,
        max_val: float | list[float] | tuple[float, ...] = 3072.0,
        dim: DimSpec | None = None,
    ) -> None:
        """Init :class:`FixedMinMaxNormalizer`.

        Args:
            keys: Key or keys to apply the transform to. If a list, the transform will be applied to each key.
            min_val: Minimum value(s) used for normalization. Scalar or length-C for per-channel.
                Default is :obj:`-1024.0`.
            max_val: Maximum value(s) used for normalization. Scalar or length-C for per-channel.
                Default is :obj:`3072.0`.
            dim: The dimension specification for this transform. Default is :obj:`None`.
                Can be set later with the :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
                If :obj:`None`, the dim will need to be set later with the
                :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
        """
        super().__init__(keys=keys, dim=dim)

        # Store as buffers to move with module device/dtype and support scripting
        self.register_buffer("_min_buf", torch.as_tensor(min_val, dtype=torch.float32))
        self.register_buffer("_max_buf", torch.as_tensor(max_val, dtype=torch.float32))

        if self._min_buf.ndim > 1 or self._max_buf.ndim > 1:
            raise ValueError(
                f"{self.__class__.__name__}: min/max must be scalar or 1D (C,), "
                f"got min={tuple(self._min_buf.shape)}, max={tuple(self._max_buf.shape)}"
            )

    def _transform(self, sample: TensorOrAnyDict) -> TensorOrAnyDict:
        """Transform pass of :class:`FixedMinMaxNormalizer`.

        Args:
            sample: The input sample containing the keys with tensor values to normalize.

        Returns:
            The input sample with the normalized tensor values in place.
        """
        for key in self.keys:
            x = sample[key]

            if self.dim.has_channels:
                if self.channels_dim is None:
                    raise ValueError("has_channels=True but channels_dim is None")
                num_channels = x.shape[self.channels_dim]
                if self._min_buf.numel() not in [1, num_channels] or self._max_buf.numel() not in [1, num_channels]:
                    raise ValueError(
                        f"{self.__class__.__name__}: min/max must be scalar or length-C; "
                        f"got min={self._min_buf.numel()}, max={self._max_buf.numel()} for C={num_channels}."
                    )
            else:
                if self._min_buf.numel() != 1 or self._max_buf.numel() != 1:
                    raise ValueError(f"{self.__class__.__name__}: min/max must be scalar when has_channels=False.")

            min_b = make_channel_broadcastable(
                param=self._min_buf,
                x=x,
                spatial_ndims=self.spatial_ndims,
                has_channels=self.dim.has_channels,
                has_temporal=self.dim.has_temporal,
            )
            max_b = make_channel_broadcastable(
                param=self._max_buf,
                x=x,
                spatial_ndims=self.spatial_ndims,
                has_channels=self.dim.has_channels,
                has_temporal=self.dim.has_temporal,
            )
            denom = (max_b - min_b).clamp(min=1e-7)
            sample[key] = (x - min_b) / denom
        return sample


class RandomScaleIntensityFixedMean(CTFMTransform):
    """Scale intensity while preserving mean intensity per-sample.

    Args:
        keys: Key or keys to apply the transform to. If a list, the transform will be applied to each key.
        prob: Probability to apply the transform per-sample. Default is ``0.1``.
        factors: Range for multiplicative factors ``f`` where output is ``x * (1 + f)``
            and then shifted to preserve the original mean. Default is ``0.1``.
        per_channel: If True, preserve mean per-channel (requires ``has_channels=True``). Default is ``False``.
        dim: The dimension specification for this transform. Default is :obj:`None`.
            Can be set later with the :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
            If :obj:`None`, the dim will need to be set later with the
            :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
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
        prob: float = 0.1,
        factors: tuple[float, float] | float = 0.1,
        per_channel: bool = False,
        dim: DimSpec | None = None,
        seed: int | str | None = None,
        filename_key: str = "filename",
    ) -> None:
        """Init :class:`RandomScaleIntensityFixedMean`.

        Args:
            keys: Key or keys to apply the transform to. If a list, the transform will be applied to each key.
            prob: Probability to apply the transform per-sample. Default is ``0.1``.
            factors: Range for multiplicative factors ``f`` where output is ``x * (1 + f)``
                and then shifted to preserve the original mean. Default is ``0.1``.
            per_channel: If True, preserve mean per-channel (requires ``has_channels=True``). Default is ``False``.
            dim: The dimension specification for this transform. Default is :obj:`None`.
                Can be set later with the :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
                If :obj:`None`, the dim will need to be set later with the
                :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
            seed: Optional seed for random operations. Can be:
                - :obj:`None`: Use the default rng state (fully random)
                - :obj:`int`: Use a fixed seed for all samples (reproducible)
                - :obj:`"filename"`: Derive seed from filename fetched from sample dict (e.g., ``sample["filename"]``)
                Default is :obj:`None`.
            filename_key: The key in the sample dict to fetch the filename from. Only used when ``seed="filename"``.
                For batched samples, the value can be a single string or a list/tuple of strings (will use first).
                Default is :obj:`"filename"`.
        """
        super().__init__(keys=keys, dim=dim, seed=seed, filename_key=filename_key)
        self.prob = float(prob)
        if isinstance(factors, (int, float)):
            self.factors = (-float(factors), float(factors))
        else:
            self.factors = (float(factors[0]), float(factors[1]))
        self.per_channel = bool(per_channel)

        # Validate per-channel parameters if dim is available
        if dim is not None and self.per_channel:
            if not dim.has_channels:
                raise ValueError("per_channel=True requires has_channels=True")

    def _transform(self, sample: TensorOrAnyDict) -> TensorOrAnyDict:
        """Transform pass of :class:`RandomScaleIntensityFixedMean`.

        Args:
            sample: The input sample containing the keys with tensor values to scale.

        Returns:
            The input sample with the scaled tensor values in place.
        """
        for key in self.keys:
            x = sample[key]
            B = x.shape[0]
            device = x.device

            apply = torch.rand(B, device=device, generator=self.rng) < self.prob
            if not apply.any():
                continue

            # Reduce over channel + temporal + spatial dims for mean preservation
            if self.per_channel:
                reduce_dims = list(self.spatial_dims)
                if self.dim.has_temporal:
                    assert self.temporal_dim is not None
                    reduce_dims.insert(0, self.temporal_dim)
                reduce_dims = tuple(reduce_dims)
            else:
                reduce_dims = sample_dim_indices(
                    x=x,
                    spatial_ndims=self.spatial_ndims,
                    has_channels=self.dim.has_channels,
                    has_temporal=self.dim.has_temporal,
                )
            orig_mean = x.mean(dim=reduce_dims, keepdim=True)

            factors = torch.empty(B, device=device).uniform_(*self.factors, generator=self.rng)
            factors = factors.view(B, *([1] * (x.ndim - 1)))
            x_scaled = x * (1 + factors)
            new_mean = x_scaled.mean(dim=reduce_dims, keepdim=True)
            x_adjusted = x_scaled + (orig_mean - new_mean)

            mask = apply.view(B, *([1] * (x.ndim - 1)))
            sample[key] = torch.where(mask, x_adjusted, x)
        return sample


class RandomStdShiftIntensity(CTFMTransform):
    """Shift intensity using a multiple of the data's standard deviation.

    Args:
        keys: Key or keys to apply the transform to. If a list, the transform will be applied to each key.
        prob: Probability to apply per-sample. Default is ``0.1``.
        factors: Range for the multiplier applied to the std. Default is ``0.1``.
        nonzero: If True, compute statistics on non-zero elements only. Default is ``False``.
        per_channel: If True, compute statistics per-channel (requires ``has_channels=True``). Default is ``False``.
        dim: The dimension specification for this transform. Default is :obj:`None`.
            Can be set later with the :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
            If :obj:`None`, the dim will need to be set later with the
            :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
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
        prob: float = 0.1,
        factors: tuple[float, float] | float = 0.1,
        nonzero: bool = False,
        per_channel: bool = False,
        dim: DimSpec | None = None,
        seed: int | str | None = None,
        filename_key: str = "filename",
    ) -> None:
        """Init :class:`RandomStdShiftIntensity`.

        Args:
            keys: Key or keys to apply the transform to. If a list, the transform will be applied to each key.
            prob: Probability to apply per-sample. Default is ``0.1``.
            factors: Range for the multiplier applied to the std. Default is ``0.1``.
            nonzero: If True, compute statistics on non-zero elements only. Default is ``False``.
            per_channel: If True, compute statistics per-channel (requires ``has_channels=True``). Default is ``False``.
            dim: The dimension specification for this transform. Default is :obj:`None`.
                Can be set later with the :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
                If :obj:`None`, the dim will need to be set later with the
                :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
            seed: Optional seed for random operations. Can be:
                - :obj:`None`: Use the default rng state (fully random)
                - :obj:`int`: Use a fixed seed for all samples (reproducible)
                - :obj:`"filename"`: Derive seed from filename fetched from sample dict (e.g., ``sample["filename"]``)
                Default is :obj:`None`.
            filename_key: The key in the sample dict to fetch the filename from. Only used when ``seed="filename"``.
                For batched samples, the value can be a single string or a list/tuple of strings (will use first).
                Default is :obj:`"filename"`.
        """
        super().__init__(keys=keys, dim=dim, seed=seed, filename_key=filename_key)
        self.prob = float(prob)
        if isinstance(factors, (int, float)):
            self.factors = (-float(factors), float(factors))
        else:
            self.factors = (float(factors[0]), float(factors[1]))
        self.nonzero = bool(nonzero)
        self.per_channel = bool(per_channel)

        # Validate per-channel parameters if dim is available
        if dim is not None and self.per_channel:
            if not dim.has_channels:
                raise ValueError("per_channel=True requires has_channels=True")

    def _transform(self, sample: TensorOrAnyDict) -> TensorOrAnyDict:
        """Transform pass of :class:`RandomStdShiftIntensity`.

        Args:
            sample: The input sample containing the keys with tensor values to shift.

        Returns:
            The input sample with the shifted tensor values in place.
        """
        for key in self.keys:
            x = sample[key]
            B = x.shape[0]
            device = x.device
            apply = torch.rand(B, device=device, generator=self.rng) < self.prob
            if not apply.any():
                continue

            if self.per_channel:
                reduce_dims = list(self.spatial_dims)
                if self.dim.has_temporal:
                    assert self.temporal_dim is not None
                    reduce_dims.insert(0, self.temporal_dim)
                reduce_dims = tuple(reduce_dims)
            else:
                reduce_dims = sample_dim_indices(
                    x=x,
                    spatial_ndims=self.spatial_ndims,
                    has_channels=self.dim.has_channels,
                    has_temporal=self.dim.has_temporal,
                )

            if self.nonzero:
                nz = x != 0
                flat = x.flatten(start_dim=1)
                mask = nz.flatten(start_dim=1).float()
                count = mask.sum(dim=-1, keepdim=True)
                mean = (flat * mask).sum(dim=-1, keepdim=True) / (count + 1e-8)
                var = ((flat - mean) ** 2 * mask).sum(dim=-1, keepdim=True) / (count.clamp(min=1.0) - 1 + 1e-8)
                std = var.clamp_min(0.0).sqrt().view(B, *([1] * (x.ndim - 1)))
            else:
                std = x.std(dim=reduce_dims, keepdim=True)

            factors = torch.empty(B, device=device).uniform_(*self.factors, generator=self.rng)
            factors = factors.view(B, *([1] * (x.ndim - 1)))
            x_shifted = x + factors * std
            mask = apply.view(B, *([1] * (x.ndim - 1)))
            sample[key] = torch.where(mask, x_shifted, x)
        return sample


class RandomGaussianNoise(CTFMTransform):
    """Add Gaussian noise with optional relative scaling and random std sampling.

    Args:
        keys: Key or keys to apply the transform to. If a list, the transform will be applied to each key.
        prob: Probability per-sample. Default is ``0.1``.
        mean: Mean of noise. Scalar or per-channel values when ``per_channel=True``.
        std: Standard deviation or upper bound for sampling when ``sample_std=True``. Default is ``0.1``.
            Scalar or per-channel values when ``per_channel=True``. Default is ``0.1``.
        relative: If True, multiply std by per-sample std of ``x``. Default is ``False``.
        sample_std: If True, sample std in [0, std]; else use fixed std. Default is ``True``.
        per_channel: If True, compute statistics per-channel and use per-channel parameters
            (requires ``has_channels=True``). Default is ``False``.
        dim: The dimension specification for this transform. Default is :obj:`None`.
            Can be set later with the :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
            If :obj:`None`, the dim will need to be set later with the
            :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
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
        prob: float = 0.1,
        mean: float | list[float] | tuple[float, ...] = 0.0,
        std: float | list[float] | tuple[float, ...] = 0.1,
        relative: bool = False,
        sample_std: bool = True,
        per_channel: bool = False,
        dim: DimSpec | None = None,
        seed: int | str | None = None,
        filename_key: str = "filename",
    ) -> None:
        """Init :class:`RandomGaussianNoise`.

        Args:
            keys: Key or keys to apply the transform to. If a list, the transform will be applied to each key.
            prob: Probability per-sample. Default is ``0.1``.
            mean: Mean of noise. Scalar or per-channel values when ``per_channel=True``.
            std: Standard deviation or upper bound for sampling when ``sample_std=True``. Default is ``0.1``.
                Scalar or per-channel values when ``per_channel=True``. Default is ``0.1``.
            relative: If True, multiply std by per-sample std of ``x``. Default is ``False``.
            sample_std: If True, sample std in [0, std]; else use fixed std. Default is ``True``.
            per_channel: If True, compute statistics per-channel and use per-channel parameters
                (requires ``has_channels=True``). Default is ``False``.
            dim: The dimension specification for this transform. Default is :obj:`None`.
                Can be set later with the :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
                If :obj:`None`, the dim will need to be set later with the
                :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
            seed: Optional seed for random operations. Can be:
                - :obj:`None`: Use the default rng state (fully random)
                - :obj:`int`: Use a fixed seed for all samples (reproducible)
                - :obj:`"filename"`: Derive seed from filename fetched from sample dict (e.g., ``sample["filename"]``)
                Default is :obj:`None`.
            filename_key: The key in the sample dict to fetch the filename from. Only used when ``seed="filename"``.
                For batched samples, the value can be a single string or a list/tuple of strings (will use first).
                Default is :obj:`"filename"`.
        """
        super().__init__(keys=keys, dim=dim, seed=seed, filename_key=filename_key)
        self.prob = float(prob)
        self.mean = mean
        self.std = std
        self.relative = bool(relative)
        self.sample_std = bool(sample_std)
        self.per_channel = bool(per_channel)

        validate_params({"mean": self.mean, "std": self.std}, self.per_channel, dim)

    def _transform(self, sample: TensorOrAnyDict) -> TensorOrAnyDict:
        """Transform pass of :class:`RandomGaussianNoise`.

        Args:
            sample: The input sample containing the keys with tensor values to add Gaussian noise to.

        Returns:
            The input sample with the Gaussian noise added to the tensor values in place.
        """
        for key in self.keys:
            x = sample[key]
            B, device, dtype = x.shape[0], x.device, x.dtype
            apply = torch.rand(B, device=device, generator=self.rng) < self.prob
            if not apply.any():
                continue

            # Convert parameters to tensors and make broadcastable
            mean_param = torch.as_tensor(self.mean, device=device, dtype=dtype)
            std_param = torch.as_tensor(self.std, device=device, dtype=dtype)

            mean_param = make_channel_broadcastable(
                mean_param,
                x,
                self.spatial_ndims,
                has_channels=self.dim.has_channels,
                has_temporal=self.dim.has_temporal,
            )
            std_param = make_channel_broadcastable(
                std_param,
                x,
                self.spatial_ndims,
                has_channels=self.dim.has_channels,
                has_temporal=self.dim.has_temporal,
            )

            # Sample std per sample if required
            if self.sample_std:
                if self.per_channel and self.dim.has_channels:
                    std_vals = torch.rand(B, x.shape[1], device=device, dtype=dtype, generator=self.rng) * std_param
                    std_vals = std_vals.view(B, x.shape[1], *([1] * (x.ndim - 2)))
                else:
                    std_vals = (
                        torch.rand(B, device=device, dtype=dtype, generator=self.rng).view(B, *([1] * (x.ndim - 1)))
                        * std_param
                    )
            else:
                std_vals = std_param

            # Relative scaling
            if self.relative:
                reduce_dims = []
                if self.dim.has_temporal:
                    reduce_dims.append(self.temporal_dim)
                reduce_dims.extend(self.spatial_dims)
                img_std = x.std(dim=tuple(reduce_dims), keepdim=True)
                std_vals = std_vals * img_std

            # Generate and apply noise
            noise = add_gaussian_noise(x, mean_param, std_vals)
            mask = apply.view(B, *([1] * (x.ndim - 1)))
            sample[key] = torch.where(mask, x + noise, x)

        return sample


class RandomRicianNoise(CTFMTransform):
    """Add Rician noise, optionally per-channel and with relative scaling.

    Args:
        keys: Key or keys to apply the transform to. If a list, the transform will be applied to each key.
        prob: Probability per-sample. Default is ``0.1``.
        mean: Mean(s) for Gaussian channels. Scalar or per-channel values when ``per_channel=True``.
        std: Std(s) for Gaussian channels. Scalar or per-channel values when ``per_channel=True``. Default is ``1.0``.
        relative: If True, scale std by per-sample/channel std of x. Default is ``False``.
        sample_std: If True, sample std in [0, std]. Default is ``True``.
        per_channel: If True, compute statistics per-channel and use per-channel parameters
            (requires ``has_channels=True``). Default is ``False``.
        dim: The dimension specification for this transform. Default is :obj:`None`.
            Can be set later with the :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
            If :obj:`None`, the dim will need to be set later with the
            :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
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
        prob: float = 0.1,
        mean: float | tuple[float, ...] = 0.0,
        std: float | tuple[float, ...] = 1.0,
        relative: bool = False,
        sample_std: bool = True,
        per_channel: bool = False,
        dim: DimSpec | None = None,
        seed: int | str | None = None,
        filename_key: str = "filename",
    ) -> None:
        """Init :class:`RandomRicianNoise`.

        Args:
            keys: Key or keys to apply the transform to. If a list, the transform will be applied to each key.
            prob: Probability per-sample. Default is ``0.1``.
            mean: Mean(s) for Gaussian channels. Scalar or per-channel values when ``per_channel=True``.
            std: Std(s) for Gaussian channels. Scalar or per-channel values when ``per_channel=True``. Default is ``1.0``.
            relative: If True, scale std by per-sample/channel std of x. Default is ``False``.
            sample_std: If True, sample std in [0, std]. Default is ``True``.
            per_channel: If True, compute statistics per-channel and use per-channel parameters
                (requires ``has_channels=True``). Default is ``False``.
            dim: The dimension specification for this transform. Default is :obj:`None`.
                Can be set later with the :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
                If :obj:`None`, the dim will need to be set later with the
                :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
            seed: Optional seed for random operations. Can be:
                - :obj:`None`: Use the default rng state (fully random)
                - :obj:`int`: Use a fixed seed for all samples (reproducible)
                - :obj:`"filename"`: Derive seed from filename fetched from sample dict (e.g., ``sample["filename"]``)
                Default is :obj:`None`.
            filename_key: The key in the sample dict to fetch the filename from. Only used when ``seed="filename"``.
                For batched samples, the value can be a single string or a list/tuple of strings (will use first).
                Default is :obj:`"filename"`.
        """
        super().__init__(keys=keys, dim=dim, seed=seed, filename_key=filename_key)
        self.prob = float(prob)
        self.mean = mean
        self.std = std
        self.relative = bool(relative)
        self.sample_std = bool(sample_std)
        self.per_channel = bool(per_channel)

        # Validate per-channel parameters
        validate_params({"mean": self.mean, "std": self.std}, self.per_channel, dim)

    def _transform(self, sample: TensorOrAnyDict) -> TensorOrAnyDict:
        """Transform pass of :class:`RandomRicianNoise`.

        Args:
            sample: The input sample containing the keys with tensor values to add Rician noise to.

        Returns:
            The input sample with the Rician noise added to the tensor values in place.
        """
        for key in self.keys:
            x = sample[key]
            B, device, dtype = x.shape[0], x.device, x.dtype
            apply = torch.rand(B, device=device, generator=self.rng) < self.prob
            if not apply.any():
                continue

            # Convert parameters to tensors and make broadcastable
            mean_param = torch.as_tensor(self.mean, device=device, dtype=dtype)
            std_param = torch.as_tensor(self.std, device=device, dtype=dtype)

            mean_param = make_channel_broadcastable(
                mean_param,
                x,
                self.spatial_ndims,
                has_channels=self.dim.has_channels,
                has_temporal=self.dim.has_temporal,
            )
            std_param = make_channel_broadcastable(
                std_param,
                x,
                self.spatial_ndims,
                has_channels=self.dim.has_channels,
                has_temporal=self.dim.has_temporal,
            )

            # Relative scaling
            if self.relative:
                reduce_dims = []
                if self.dim.has_temporal:
                    reduce_dims.append(self.temporal_dim)
                reduce_dims.extend(self.spatial_dims)
                img_std = x.std(dim=tuple(reduce_dims), keepdim=True)
                std_vals = std_param * img_std
            else:
                std_vals = std_param

            # Sample std per sample if required
            if self.sample_std:
                if self.per_channel and self.dim.has_channels:
                    std_vals = (
                        torch.rand(B, x.shape[1], device=device, dtype=dtype, generator=self.rng).view(
                            B, x.shape[1], *([1] * (x.ndim - 2))
                        )
                        * std_vals
                    )
                else:
                    std_vals = (
                        torch.rand(B, device=device, dtype=dtype, generator=self.rng).view(B, *([1] * (x.ndim - 1)))
                        * std_vals
                    )

            # Generate and apply Rician noise
            noise1, noise2 = add_rician_noise(x, mean_param, std_vals)
            x_noisy = torch.sqrt(torch.pow(x + noise1, 2) + torch.pow(noise2, 2))

            mask = apply.view(B, *([1] * (x.ndim - 1)))
            sample[key] = torch.where(mask, x_noisy, x)

        return sample


class RandomGibbsNoise(CTFMTransform):
    """Apply Gibbs ringing-like artifact by high-pass filtering in k-space.

    Applies a frequency-domain high-pass filter controlled by ``alpha`` over the
    last 2 or 3 spatial dims, handling arbitrary leading dims via broadcasting.

    Args:
        keys: Key or keys to apply the transform to. If a list, the transform will be applied to each key.
        prob: Probability per-sample. Default is ``0.1``.
        alpha: Intensity parameter in [0,1] or range to sample from. Default is ``(0.0, 1.0)``.
        per_channel: If True, requires ``has_channels=True``. Note: filtering applies same operation to all channels.
            Default is ``False``.
        dim: The dimension specification for this transform. Default is :obj:`None`.
            Can be set later with the :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
            If :obj:`None`, the dim will need to be set later with the
            :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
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
        prob: float = 0.1,
        alpha: float | tuple[float, float] = (0.0, 1.0),
        per_channel: bool = False,
        dim: DimSpec | None = None,
        seed: int | str | None = None,
        filename_key: str = "filename",
    ) -> None:
        """Init :class:`RandomGibbsNoise`.

        Args:
            keys: Key or keys to apply the transform to. If a list, the transform will be applied to each key.
            prob: Probability per-sample. Default is ``0.1``.
            alpha: Intensity parameter in [0,1] or range to sample from. Default is ``(0.0, 1.0)``.
            per_channel: If True, requires ``has_channels=True``. Note: filtering applies same operation to all
                channels. Default is ``False``.
            dim: The dimension specification for this transform. Default is :obj:`None`.
                Can be set later with the :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
                If :obj:`None`, the dim will need to be set later with the
                :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
            seed: Optional seed for random operations. Can be:
                - :obj:`None`: Use the default rng state (fully random)
                - :obj:`int`: Use a fixed seed for all samples (reproducible)
                - :obj:`"filename"`: Derive seed from filename fetched from sample dict (e.g., ``sample["filename"]``)
                Default is :obj:`None`.
            filename_key: The key in the sample dict to fetch the filename from. Only used when ``seed="filename"``.
                For batched samples, the value can be a single string or a list/tuple of strings (will use first).
                Default is :obj:`"filename"`.
        """
        super().__init__(keys=keys, dim=dim, seed=seed, filename_key=filename_key)
        self.prob = float(prob)
        self.per_channel = bool(per_channel)
        if isinstance(alpha, (int, float)):
            self.alpha = (0.0, float(alpha))
        else:
            self.alpha = (float(alpha[0]), float(alpha[1]))
        if not (0.0 <= self.alpha[0] <= 1.0 and 0.0 <= self.alpha[1] <= 1.0):
            raise ValueError("alpha must be within [0,1]")
        if self.alpha[0] > self.alpha[1]:
            raise ValueError("alpha range invalid: a <= b required")

        # Validate per-channel parameters if dim is available
        if dim is not None and self.per_channel:
            if not dim.has_channels:
                raise ValueError("per_channel=True requires has_channels=True")

        if dim is not None and not dim.has_channels:
            raise ValueError("Spatial filtering transforms require has_channels=True for kornia compatibility")

    def _transform(self, sample: TensorOrAnyDict) -> TensorOrAnyDict:
        """Transform pass of :class:`RandomGibbsNoise`.

        Args:
            sample: The input sample containing the keys with tensor values to apply Gibbs noise to.

        Returns:
            The input sample with the Gibbs noise applied to the tensor values in place.
        """
        for key in self.keys:
            x = sample[key]
            B = x.shape[0]
            device = x.device
            apply = torch.rand(B, device=device, generator=self.rng) < self.prob
            if not apply.any():
                continue

            alpha_vals = torch.empty(B, device=device).uniform_(*self.alpha, generator=self.rng)
            x_transformed = apply_gibbs_filter(x, alpha_vals)

            mask = apply.view(B, *([1] * (x.ndim - 1)))
            sample[key] = torch.where(mask, x_transformed, x)
        return sample


class RandomGaussianSharpen(CTFMTransform):
    """Unsharp masking via difference of Gaussians with random sigmas and weight.

    Args:
        keys: Key or keys to apply the transform to. If a list, the transform will be applied to each key.
        prob: Probability per-sample. Default is ``0.1``.
        sigma1_x, sigma1_y, sigma1_z: Ranges for the first Gaussian blur sigmas.
        sigma2_x, sigma2_y, sigma2_z: Ranges (or fixed) for the second Gaussian blur.
        alpha: Range for the sharpening weight. Default is ``(10.0, 30.0)``.
        kernel_size: Kernel size(s) used for filtering. Default is ``(9, 9, 9)``.
        per_channel: If True, requires ``has_channels=True``. Note: filtering applies same operation to all channels.
            Default is ``False``.
        dim: The dimension specification for this transform. Default is :obj:`None`.
            Can be set later with the :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
            If :obj:`None`, the dim will need to be set later with the
            :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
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
        prob: float = 0.1,
        sigma1_x: tuple[float, float] = (0.5, 1.0),
        sigma1_y: tuple[float, float] = (0.5, 1.0),
        sigma1_z: tuple[float, float] = (0.5, 1.0),
        sigma2_x: tuple[float, float] | float = 0.5,
        sigma2_y: tuple[float, float] | float = 0.5,
        sigma2_z: tuple[float, float] | float = 0.5,
        alpha: tuple[float, float] = (10.0, 30.0),
        kernel_size: int | tuple[int, int] | tuple[int, int, int] = (9, 9, 9),
        per_channel: bool = False,
        dim: DimSpec | None = None,
        seed: int | str | None = None,
        filename_key: str = "filename",
    ) -> None:
        """Init :class:`RandomGaussianSharpen`.

        Args:
            keys: Key or keys to apply the transform to. If a list, the transform will be applied to each key.
            prob: Probability per-sample. Default is ``0.1``.
            sigma1_x, sigma1_y, sigma1_z: Ranges for the first Gaussian blur sigmas.
            sigma2_x, sigma2_y, sigma2_z: Ranges (or fixed) for the second Gaussian blur.
            alpha: Range for the sharpening weight. Default is ``(10.0, 30.0)``.
            kernel_size: Kernel size(s) used for filtering. Default is ``(9, 9, 9)``.
            per_channel: If True, requires ``has_channels=True``. Note: filtering applies same operation to all
                channels. Default is ``False``.
            dim: The dimension specification for this transform. Default is :obj:`None`.
                Can be set later with the :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
                If :obj:`None`, the dim will need to be set later with the
                :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
            seed: Optional seed for random operations. Can be:
                - :obj:`None`: Use the default rng state (fully random)
                - :obj:`int`: Use a fixed seed for all samples (reproducible)
                - :obj:`"filename"`: Derive seed from filename fetched from sample dict (e.g., ``sample["filename"]``)
                Default is :obj:`None`.
            filename_key: The key in the sample dict to fetch the filename from. Only used when ``seed="filename"``.
                For batched samples, the value can be a single string or a list/tuple of strings (will use first).
                Default is :obj:`"filename"`.
        """
        super().__init__(keys=keys, dim=dim, seed=seed, filename_key=filename_key)
        self.prob = float(prob)
        self.sigma1_x = sigma1_x
        self.sigma1_y = sigma1_y
        self.sigma1_z = sigma1_z
        self.sigma2_x = sigma2_x
        self.sigma2_y = sigma2_y
        self.sigma2_z = sigma2_z
        self.alpha = alpha
        self.kernel_size = kernel_size
        self.per_channel = bool(per_channel)

        # Validate per-channel parameters if dim is available
        if dim is not None and self.per_channel:
            if not dim.has_channels:
                raise ValueError("per_channel=True requires has_channels=True")

        # Spatial filtering transforms require channels for kornia compatibility
        if dim is not None and not dim.has_channels:
            raise ValueError("Spatial filtering transforms require has_channels=True for kornia compatibility")

    def _transform(self, sample: TensorOrAnyDict) -> TensorOrAnyDict:
        """Transform pass of :class:`RandomGaussianSharpen`.

        Args:
            sample: The input sample containing the keys with tensor values to sharpen.

        Returns:
            The input sample with the sharpened tensor values in place.
        """
        for key in self.keys:
            x = sample[key]
            B = x.shape[0]
            device = x.device
            apply = torch.rand(B, device=device, generator=self.rng) < self.prob
            if not apply.any():
                continue

            spatial_ndims = self.spatial_ndims
            x_to_transform = x[apply]
            n = x_to_transform.shape[0]
            if n == 0:
                continue

            if spatial_ndims == 2:
                _ks = self.kernel_size
                ks2d: tuple[int, int] = (_ks, _ks) if isinstance(_ks, int) else (_ks[-2], _ks[-1])

                s1x = torch.empty(n, device=device).uniform_(*self.sigma1_x, generator=self.rng)
                s1y = torch.empty(n, device=device).uniform_(*self.sigma1_y, generator=self.rng)

                def _sample_s2(s2, s1):
                    if isinstance(s2, (int, float)):
                        r = torch.rand(n, device=device, generator=self.rng)
                        return float(s2) + r * (s1 - float(s2))
                    return torch.empty(n, device=device).uniform_(*s2, generator=self.rng)

                s2x = _sample_s2(self.sigma2_x, s1x)
                s2y = _sample_s2(self.sigma2_y, s1y)
                sigma1 = torch.stack([s1x, s1y], dim=1)
                sigma2 = torch.stack([s2x, s2y], dim=1)
                blurred1 = gaussian_blur2d(x_to_transform, ks2d, sigma1)
                blurred2 = gaussian_blur2d(x_to_transform, ks2d, sigma2)
                alpha = torch.empty(n, device=device).uniform_(*self.alpha, generator=self.rng).view(n, 1, 1, 1)
                sharpened = x_to_transform + alpha * (blurred1 - blurred2)
            elif spatial_ndims == 3:
                _ks = self.kernel_size
                ks: tuple[int, int, int] = (_ks, _ks, _ks) if isinstance(_ks, int) else (_ks[0], _ks[1], _ks[-1])
                s1x = torch.empty(n, device=device).uniform_(*self.sigma1_x, generator=self.rng)
                s1y = torch.empty(n, device=device).uniform_(*self.sigma1_y, generator=self.rng)
                s1z = torch.empty(n, device=device).uniform_(*self.sigma1_z, generator=self.rng)

                def _sample_s2(s2, s1):
                    if isinstance(s2, (int, float)):
                        r = torch.rand(n, device=device, generator=self.rng)
                        return float(s2) + r * (s1 - float(s2))
                    return torch.empty(n, device=device).uniform_(*s2, generator=self.rng)

                s2x = _sample_s2(self.sigma2_x, s1x)
                s2y = _sample_s2(self.sigma2_y, s1y)
                s2z = _sample_s2(self.sigma2_z, s1z)
                sharpened = x_to_transform.clone()
                for i in range(n):
                    k1 = get_gaussian_kernel3d(
                        kernel_size=ks, sigma=(s1x[i].item(), s1y[i].item(), s1z[i].item()), device=device
                    )
                    k2 = get_gaussian_kernel3d(
                        kernel_size=ks, sigma=(s2x[i].item(), s2y[i].item(), s2z[i].item()), device=device
                    )
                    b1 = filter3d(x_to_transform[i : i + 1], k1, border_type="reflect")[0]
                    b2 = filter3d(x_to_transform[i : i + 1], k2, border_type="reflect")[0]
                    a = torch.empty((), device=device).uniform_(*self.alpha, generator=self.rng)
                    sharpened[i] = x_to_transform[i] + a * (b1 - b2)
            else:
                raise NotImplementedError("only supports 2D or 3D inputs")

            out = x.clone()
            out[apply] = sharpened
            sample[key] = out
        return sample


class RandomGaussianSmooth(CTFMTransform):
    """Apply Gaussian smoothing with random sigma (isotropic or anisotropic).

    Args:
        keys: Key or keys to apply the transform to. If a list, the transform will be applied to each key.
        prob: Probability per-sample. Default is ``0.1``.
        sigma: Sigma specification: fixed isotropic float, isotropic range, or per-dim ranges for 3D.
            Default is ``(0.5, 1.5)``.
        kernel_size: Kernel size for filtering. Default is ``(9, 9, 9)``.
        border_type: Border type for filtering. Default is ``"reflect"``.
        per_channel: If True, requires ``has_channels=True``. Note: filtering applies same operation to all channels.
            Default is ``False``.
        dim: The dimension specification for this transform. Default is :obj:`None`.
            Can be set later with the :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
            If :obj:`None`, the dim will need to be set later with the
            :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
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
        prob: float = 0.1,
        sigma: tuple[float, float] | tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | float = (
            0.5,
            1.5,
        ),
        kernel_size: tuple[int, int] | tuple[int, int, int] = (9, 9, 9),
        border_type: str = "reflect",
        per_channel: bool = False,
        dim: DimSpec | None = None,
        seed: int | str | None = None,
        filename_key: str = "filename",
    ) -> None:
        """Init :class:`RandomGaussianSmooth`.

        Args:
            keys: Key or keys to apply the transform to. If a list, the transform will be applied to each key.
            prob: Probability per-sample. Default is ``0.1``.
            sigma: Sigma specification: fixed isotropic float, isotropic range, or per-dim ranges for 3D.
                Default is ``(0.5, 1.5)``.
            kernel_size: Kernel size for filtering. Default is ``(9, 9, 9)``.
            border_type: Border type for filtering. Default is ``"reflect"``.
            per_channel: If True, requires ``has_channels=True``. Note: filtering applies same operation to all
                channels. Default is ``False``.
            dim: The dimension specification for this transform. Default is :obj:`None`.
                Can be set later with the :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
                If :obj:`None`, the dim will need to be set later with the
                :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
            seed: Optional seed for random operations. Can be:
                - :obj:`None`: Use the default rng state (fully random)
                - :obj:`int`: Use a fixed seed for all samples (reproducible)
                - :obj:`"filename"`: Derive seed from filename fetched from sample dict (e.g., ``sample["filename"]``)
                Default is :obj:`None`.
            filename_key: The key in the sample dict to fetch the filename from. Only used when ``seed="filename"``.
                For batched samples, the value can be a single string or a list/tuple of strings (will use first).
                Default is :obj:`"filename"`.
        """
        super().__init__(keys=keys, dim=dim, seed=seed, filename_key=filename_key)
        self.prob = float(prob)
        self.kernel_size = kernel_size
        self.border_type = border_type
        if isinstance(sigma, (int, float)):
            self._isotropic = True
            self._sigma = (float(sigma), float(sigma))
        else:
            sigma_list = list(sigma)
            if len(sigma_list) == 2 and isinstance(sigma_list[0], (int, float)):
                # sigma is tuple[float, float] - isotropic range
                self._isotropic = True
                self._sigma = (float(sigma_list[0]), float(sigma_list[1]))
            elif len(sigma_list) == 3:
                # sigma is tuple[tuple[float, float], ...] - per-axis ranges
                s0, s1, s2 = sigma_list[0], sigma_list[1], sigma_list[2]
                if not isinstance(s0, tuple) or not isinstance(s1, tuple) or not isinstance(s2, tuple):
                    raise ValueError("Invalid sigma specification")
                self._isotropic = False
                self._sigma_x = (float(s0[0]), float(s0[1]))
                self._sigma_y = (float(s1[0]), float(s1[1]))
                self._sigma_z = (float(s2[0]), float(s2[1]))
            else:
                raise ValueError("Invalid sigma specification")

        self.per_channel = bool(per_channel)

        # Validate per-channel parameters if dim is available
        if dim is not None and self.per_channel:
            if not dim.has_channels:
                raise ValueError("per_channel=True requires has_channels=True")

        # Spatial filtering transforms require channels for kornia compatibility
        if dim is not None and not dim.has_channels:
            raise ValueError("Spatial filtering transforms require has_channels=True for kornia compatibility")

    def _transform(self, sample: TensorOrAnyDict) -> TensorOrAnyDict:
        """Transform pass of :class:`RandomGaussianSmooth`.

        Args:
            sample: The input sample containing the keys with tensor values to smooth.

        Returns:
            The input sample with the smoothed tensor values in place.
        """
        for key in self.keys:
            x = sample[key]
            B = x.shape[0]
            device = x.device
            apply = torch.rand(B, device=device, generator=self.rng) < self.prob
            if not apply.any():
                continue

            spatial_ndims = self.spatial_ndims
            x_smoothed = x.clone()

            if spatial_ndims == 2:
                ks = self.kernel_size
                ks2d: tuple[int, int] = (ks[-2], ks[-1])

                # Per-sample sampling (original behavior)
                if self._isotropic:
                    s = torch.empty(B, device=device).uniform_(*self._sigma, generator=self.rng)
                    sigma = torch.stack([s, s], dim=1)
                else:
                    sx = torch.empty(B, device=device).uniform_(*self._sigma_x, generator=self.rng)
                    sy = torch.empty(B, device=device).uniform_(*self._sigma_y, generator=self.rng)
                    sigma = torch.stack([sx, sy], dim=1)
                x_smoothed[apply] = gaussian_blur2d(x[apply], ks2d, sigma[apply])
            elif spatial_ndims == 3:
                _ks = self.kernel_size
                ks: tuple[int, int, int] = (_ks[0], _ks[1], _ks[-1])
                if self._isotropic:
                    s = (
                        torch.empty(B, device=device)
                        .uniform_(*self._sigma, generator=self.rng)
                        .unsqueeze(1)
                        .expand(-1, 3)
                    )
                    k = get_gaussian_kernel3d(kernel_size=ks, sigma=s, device=device)
                    x_smoothed[apply] = filter3d(x[apply], k[apply], border_type=self.border_type)
                else:
                    idx = torch.where(apply)[0]
                    for i in idx.tolist():
                        sx = torch.empty((), device=device).uniform_(*self._sigma_x, generator=self.rng).item()
                        sy = torch.empty((), device=device).uniform_(*self._sigma_y, generator=self.rng).item()
                        sz = torch.empty((), device=device).uniform_(*self._sigma_z, generator=self.rng).item()
                        k = get_gaussian_kernel3d(kernel_size=ks, sigma=(sx, sy, sz), device=device)
                        x_smoothed[i : i + 1] = filter3d(x[i : i + 1], k, border_type=self.border_type)
            else:
                raise NotImplementedError("only supports 2D or 3D inputs")

            mask = apply.view(B, *([1] * (x.ndim - 1)))
            sample[key] = torch.where(mask, x_smoothed, x)
        return sample


class RandomBiasField(CTFMTransform):
    """Apply multiplicative polynomial bias field to simulate MR bias.

    Args:
        keys: Key or keys to apply the transform to. If a list, the transform will be applied to each key.
        prob: Probability per-sample to apply. Default is ``0.1``.
        degree: Total polynomial degree (>=1).
        coeff_range: Range for random coefficients. Default is ``(0.0, 0.1)``.
        per_channel: If True, generate separate bias field per channel (requires ``has_channels=True``).
            Default is ``False``.
        dim: The dimension specification for this transform. Default is :obj:`None`.
            Can be set later with the :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
            If :obj:`None`, the dim will need to be set later with the
            :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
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
        prob: float = 0.1,
        degree: int = 3,
        coeff_range: tuple[float, float] = (0.0, 0.1),
        per_channel: bool = False,
        dim: DimSpec | None = None,
        seed: int | str | None = None,
        filename_key: str = "filename",
    ) -> None:
        """Init :class:`RandomBiasField`.

        Args:
            keys: Key or keys to apply the transform to. If a list, the transform will be applied to each key.
            prob: Probability per-sample to apply. Default is ``0.1``.
            degree: Total polynomial degree (>=1).
            coeff_range: Range for random coefficients. Default is ``(0.0, 0.1)``.
            per_channel: If True, generate separate bias field per channel (requires ``has_channels=True``).
                Default is ``False``.
            dim: The dimension specification for this transform. Default is :obj:`None`.
                Can be set later with the :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
                If :obj:`None`, the dim will need to be set later with the
                :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
            seed: Optional seed for random operations. Can be:
                - :obj:`None`: Use the default rng state (fully random)
                - :obj:`int`: Use a fixed seed for all samples (reproducible)
                - :obj:`"filename"`: Derive seed from filename fetched from sample dict (e.g., ``sample["filename"]``)
                Default is :obj:`None`.
            filename_key: The key in the sample dict to fetch the filename from. Only used when ``seed="filename"``.
                For batched samples, the value can be a single string or a list/tuple of strings (will use first).
                Default is :obj:`"filename"`.
        """
        super().__init__(keys=keys, dim=dim, seed=seed, filename_key=filename_key)
        if degree < 1:
            raise ValueError("degree must be >= 1")
        self.prob = float(prob)
        self.degree = int(degree)
        self.coeff_range = (float(coeff_range[0]), float(coeff_range[1]))
        self.per_channel = bool(per_channel)

        # Validate per-channel parameters if dim is available
        if dim is not None and self.per_channel:
            if not dim.has_channels:
                raise ValueError("per_channel=True requires has_channels=True")

    def _transform(self, sample: TensorOrAnyDict) -> TensorOrAnyDict:
        """Transform pass of :class:`RandomBiasField`.

        Args:
            sample: The input sample containing the keys with tensor values to apply bias field to.

        Returns:
            The input sample with the bias field applied to the tensor values in place.
        """
        for key in self.keys:
            x = sample[key]
            B = x.shape[0]
            device = x.device
            apply = torch.rand(B, device=device, generator=self.rng) < self.prob
            if not apply.any():
                continue
            spatial_shape = x.shape[-self.spatial_ndims :]
            idx = torch.where(apply)[0]
            biased = x.clone()

            for i in idx.tolist():
                if self.per_channel and self.dim.has_channels:
                    # Generate separate bias field per channel
                    assert self.channels_dim is not None
                    num_channels = x.shape[self.channels_dim]
                    field = torch.zeros((num_channels, *spatial_shape), device=device)
                    for c in range(num_channels):
                        field[c] = generate_polynomial_bias_field(spatial_shape, self.degree, self.coeff_range, device)
                else:
                    # Generate single bias field (shared across channels or no channels)
                    field = generate_polynomial_bias_field(spatial_shape, self.degree, self.coeff_range, device)
                    if self.dim.has_channels:
                        assert self.channels_dim is not None
                        field = field.unsqueeze(0).expand(x.shape[self.channels_dim], *spatial_shape)
                    else:
                        field = field.unsqueeze(0)
                biased[i] = x[i] * torch.exp(field)
            sample[key] = biased
        return sample


class RandomAdjustContrast(CTFMTransform):
    """Adjust contrast by gamma transform, with options to invert and retain stats.

    Args:
        keys: Key or keys to apply the transform to. If a list, the transform will be applied to each key.
        prob: Probability per-sample. Default is ``0.1``.
        gamma: Range for gamma; if scalar, sampled in [gamma, gamma].
        invert_image: If True, negate image before and after transform. Default is ``False``.
        retain_stats: If True, adjust to match original mean/std per-sample (per-channel). Default is ``False``.
        per_channel: If True, compute statistics per-channel (requires ``has_channels=True``). Default is ``False``.
        dim: The dimension specification for this transform. Default is :obj:`None`.
            Can be set later with the :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
            If :obj:`None`, the dim will need to be set later with the
            :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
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
        prob: float = 0.1,
        gamma: tuple[float, float] | float = (0.5, 4.5),
        invert_image: bool = False,
        retain_stats: bool = False,
        per_channel: bool = False,
        dim: DimSpec | None = None,
        seed: int | str | None = None,
        filename_key: str = "filename",
    ) -> None:
        """Init :class:`RandomAdjustContrast`.

        Args:
            keys: Key or keys to apply the transform to. If a list, the transform will be applied to each key.
            prob: Probability per-sample. Default is ``0.1``.
            gamma: Range for gamma; if scalar, sampled in [gamma, gamma].
            invert_image: If True, negate image before and after transform. Default is ``False``.
            retain_stats: If True, adjust to match original mean/std per-sample (per-channel). Default is ``False``.
            per_channel: If True, compute statistics per-channel (requires ``has_channels=True``). Default is ``False``.
            dim: The dimension specification for this transform. Default is :obj:`None`.
                Can be set later with the :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
                If :obj:`None`, the dim will need to be set later with the
                :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
            seed: Optional seed for random operations. Can be:
                - :obj:`None`: Use the default rng state (fully random)
                - :obj:`int`: Use a fixed seed for all samples (reproducible)
                - :obj:`"filename"`: Derive seed from filename fetched from sample dict (e.g., ``sample["filename"]``)
                Default is :obj:`None`.
            filename_key: The key in the sample dict to fetch the filename from. Only used when ``seed="filename"``.
                For batched samples, the value can be a single string or a list/tuple of strings (will use first).
                Default is :obj:`"filename"`.
        """
        super().__init__(keys=keys, dim=dim, seed=seed, filename_key=filename_key)
        self.prob = float(prob)
        self.gamma = (
            (float(gamma), float(gamma)) if isinstance(gamma, (int, float)) else (float(gamma[0]), float(gamma[1]))
        )
        self.invert_image = bool(invert_image)
        self.retain_stats = bool(retain_stats)
        self.per_channel = bool(per_channel)

        # Validate per-channel parameters if dim is available
        if dim is not None and self.per_channel:
            if not dim.has_channels:
                raise ValueError("per_channel=True requires has_channels=True")

    def _transform(self, sample: TensorOrAnyDict) -> TensorOrAnyDict:
        """Transform pass of :class:`RandomAdjustContrast`.

        Args:
            sample: The input sample containing the keys with tensor values to adjust contrast of.

        Returns:
            The input sample with the contrast adjusted tensor values in place.
        """
        for key in self.keys:
            x = sample[key]
            B = x.shape[0]
            device = x.device
            apply = torch.rand(B, device=device, generator=self.rng) < self.prob
            if not apply.any():
                continue

            # Reduce dims for stats: spatial + temporal only
            # If per_channel=True, exclude channel dimension from reduction
            reduce_dims = list(self.spatial_dims)
            if self.dim.has_temporal:
                assert self.temporal_dim is not None
                reduce_dims = [self.temporal_dim] + reduce_dims
            if not self.per_channel and self.dim.has_channels:
                assert self.channels_dim is not None
                reduce_dims = [self.channels_dim] + reduce_dims

            if self.retain_stats:
                orig_mean = x.mean(dim=tuple(reduce_dims), keepdim=True)
                orig_std = x.std(dim=tuple(reduce_dims), keepdim=True)

            if self.invert_image:
                x = -x

            gamma_vals = torch.empty(B, device=device).uniform_(*self.gamma, generator=self.rng)
            gamma_vals = gamma_vals.view(B, *([1] * (x.ndim - 1)))

            x_min = x.amin(dim=tuple(reduce_dims), keepdim=True)
            x_range = x.amax(dim=tuple(reduce_dims), keepdim=True) - x_min
            x_norm = (x - x_min) / (x_range + 1e-7)
            x_adj = torch.pow(x_norm, gamma_vals) * x_range + x_min

            if self.invert_image:
                x_adj = -x_adj

            if self.retain_stats:
                curr_mean = x_adj.mean(dim=tuple(reduce_dims), keepdim=True)
                curr_std = x_adj.std(dim=tuple(reduce_dims), keepdim=True)
                x_adj = (x_adj - curr_mean) / (curr_std + 1e-7) * orig_std + orig_mean

            mask = apply.view(B, *([1] * (x.ndim - 1)))
            sample[key] = torch.where(mask, x_adj, sample[key])
        return sample


class RandomScaleIntensity(CTFMTransform):
    """Scale intensities by :math:`v \\leftarrow v \\times (1 + \\text{factor})`, optionally per-channel.

    Args:
        keys: Key or keys to apply the transform to. If a list, the transform will be applied to each key.
        prob: Probability per-sample. Default is ``0.1``.
        factors: Range of multiplicative factors. Default is ``0.1``.
        per_channel: If True, compute statistics per-channel (requires ``has_channels=True``). Default is ``False``.
        dim: The dimension specification for this transform. Default is :obj:`None`.
            Can be set later with the :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
            If :obj:`None`, the dim will need to be set later with the
            :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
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
        prob: float = 0.1,
        factors: tuple[float, float] | float = 0.1,
        per_channel: bool = False,
        dim: DimSpec | None = None,
        seed: int | str | None = None,
        filename_key: str = "filename",
    ) -> None:
        """Init :class:`RandomScaleIntensity`.

        Args:
            keys: Key or keys to apply the transform to. If a list, the transform will be applied to each key.
            prob: Probability per-sample. Default is ``0.1``.
            factors: Range of multiplicative factors. Default is ``0.1``.
            per_channel: If True, compute statistics per-channel (requires ``has_channels=True``). Default is ``False``.
            dim: The dimension specification for this transform. Default is :obj:`None`.
                Can be set later with the :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
                If :obj:`None`, the dim will need to be set later with the
                :meth:`~ctfm.data.transforms.base.CTFMTransform.dim` setter.
            seed: Optional seed for random operations. Can be:
                - :obj:`None`: Use the default rng state (fully random)
                - :obj:`int`: Use a fixed seed for all samples (reproducible)
                - :obj:`"filename"`: Derive seed from filename fetched from sample dict (e.g., ``sample["filename"]``)
                Default is :obj:`None`.
            filename_key: The key in the sample dict to fetch the filename from. Only used when ``seed="filename"``.
                For batched samples, the value can be a single string or a list/tuple of strings (will use first).
                Default is :obj:`"filename"`.
        """
        super().__init__(keys=keys, dim=dim, seed=seed, filename_key=filename_key)
        self.prob = float(prob)
        if isinstance(factors, (int, float)):
            self.factors = (-float(factors), float(factors))
        else:
            self.factors = (float(factors[0]), float(factors[1]))
        self.per_channel = bool(per_channel)

        # Validate per-channel parameters if dim is available
        if dim is not None and self.per_channel:
            if not dim.has_channels:
                raise ValueError("per_channel=True requires has_channels=True")

    def _transform(self, sample: TensorOrAnyDict) -> TensorOrAnyDict:
        """Transform pass of :class:`RandomScaleIntensity`.

        Args:
            sample: The input sample containing the keys with tensor values to scale.

        Returns:
            The input sample with the scaled tensor values in place.
        """
        for key in self.keys:
            x = sample[key]
            B = x.shape[0]
            device = x.device
            apply = torch.rand(B, device=device, generator=self.rng) < self.prob
            if not apply.any():
                continue

            f = torch.empty(B, device=device).uniform_(*self.factors, generator=self.rng)
            shape = [B] + [1] * (x.ndim - 1)
            f = f.view(*shape)

            x_scaled = x * (1 + f)
            mask = apply.view(B, *([1] * (x.ndim - 1)))
            sample[key] = torch.where(mask, x_scaled, x)
        return sample
