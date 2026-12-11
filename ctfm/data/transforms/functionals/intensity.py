"""Intensity functional utilities for CTFM."""

import torch

__all__ = [
    "add_gaussian_noise",
    "add_rician_noise",
    "apply_gibbs_filter",
    "clip_values",
    "compute_percentile_tensor",
    "EPS",
    "generate_polynomial_bias_field",
    "minmax_normalize",
    "normalize",
    "zscore_normalize",
]

EPS = 1e-7


def clip_values(x: torch.Tensor, min_val: float, max_val: float) -> torch.Tensor:
    """Clip a tensor to the given values.

    Args:
        x: The tensor to clip.
        min_val: The minimum value to clip to.
        max_val: The maximum value to clip to.

    Returns:
        The clipped tensor.
    """
    return torch.clamp(x, min_val, max_val)


def minmax_normalize(x: torch.Tensor, reduce_dims: tuple[int, ...]) -> torch.Tensor:
    """Minmax normalize a tensor over the given dimensions.

    Args:
        x: The tensor to normalize.
        reduce_dims: The dimensions to reduce over. E.g. (0, 1) for a 2D image (non-batch).

    Returns:
        The normalized tensor.
    """
    min_val = x.amin(dim=reduce_dims, keepdim=True)
    max_val = x.amax(dim=reduce_dims, keepdim=True)
    denom = (max_val - min_val).clamp(min=EPS)
    return (x - min_val) / denom


def normalize(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """Normalize a tensor with the given mean and std.

    Args:
        x: The tensor to normalize.
        mean: The mean to subtract.
        std: The std to divide by.
        eps: The epsilon to add to the std. Default is :obj:`EPS`.

    Returns:
        The normalized tensor.
    """
    return (x - mean) / (std + eps)


def zscore_normalize(
    x: torch.Tensor, reduce_dims: tuple[int, ...] | None = None, return_mean_std: bool = False
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Z-score normalize a tensor over the given dimensions.

    Args:
        x: The tensor to normalize.
        reduce_dims: The dimensions to reduce over.

    Returns:
        The normalized tensor.
    """
    if reduce_dims is None:
        reduce_dims = tuple(range(x.ndim))

    mean = x.mean(dim=reduce_dims, keepdim=True)
    std = x.std(dim=reduce_dims, keepdim=True)
    if return_mean_std:
        return (x - mean) / (std + EPS), mean, std
    else:
        return (x - mean) / (std + EPS)


def compute_percentile_tensor(
    x: torch.Tensor,
    percentile: float | None,
    per_channel: bool,
    channels_dim: int | None,
    spatial_dims: tuple[int, ...],
    magnitude: bool = False,
) -> torch.Tensor:
    """Compute a percentile (or max if None) per-sample (and optionally per-channel).

    Args:
        x: Input tensor of shape [B][C?][T?][S1...Sk].
        percentile: Percentile in [0, 1]; if None, compute max instead.
        per_channel: Whether to compute per-channel (adds C dim to reduction context).
        channels_dim: Channel dimension index (may be None).
        spatial_dims: Tuple of spatial dimension indices.
        magnitude: If True, use abs(x) before computing percentile/max.

    Returns:
        Tensor of shape broadcastable to ``x`` (same leading dims, singleton trailing dims).
    """
    if magnitude:
        x = torch.abs(x)

    if per_channel:
        if channels_dim is None:
            raise ValueError("per_channel=True requires a valid channels_dim.")
        flat_start_dim = channels_dim + 1
    else:
        flat_start_dim = min(spatial_dims) - 1 if spatial_dims else 1

    flat = x.flatten(flat_start_dim)

    if percentile is None:
        stat = flat.max(dim=-1, keepdim=True).values
    else:
        if not (0.0 <= percentile <= 1.0):
            raise ValueError(f"percentile must be in [0, 1], got {percentile}.")
        stat = torch.quantile(flat, q=percentile, dim=-1, keepdim=True)

    bshape = x.shape[:flat_start_dim] + (1,) * (x.ndim - flat_start_dim)
    return stat.reshape(bshape)


def add_gaussian_noise(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """Generate Gaussian noise broadcastable to ``x`` and scale by ``std``, add ``mean``.

    Args:
        x: Reference tensor for shape/device/dtype.
        mean: Broadcastable mean tensor.
        std: Broadcastable standard deviation tensor.

    Returns:
        A noise tensor scaled and shifted to match the provided ``mean`` and ``std``.
    """
    noise = torch.randn_like(x)
    return noise * std + mean


def add_rician_noise(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate two Gaussian noise components for Rician magnitude formation.

    Args:
        x: Reference tensor for shape/device/dtype.
        mean: Broadcastable mean tensor.
        std: Broadcastable standard deviation tensor.

    Returns:
        A tuple of two independent Gaussian noise tensors.
    """
    noise1 = torch.randn_like(x) * std + mean
    noise2 = torch.randn_like(x) * std + mean
    return noise1, noise2


def apply_gibbs_filter(x: torch.Tensor, alpha_vals: torch.Tensor) -> torch.Tensor:
    """Apply Gibbs-like high-pass filtering in frequency space for 2D/3D spatial tensors.

    Args:
        x: Input tensor with batch-first layout; last 2 or 3 dims are spatial.
        alpha_vals: Per-batch alpha values in ``[0, 1]`` with shape ``[B]``.

    Returns:
        The filtered tensor with the same shape as ``x``.
    """
    spatial_dims = x.dim() - 2
    if spatial_dims == 2:
        h, w = x.shape[-2:]
        device = x.device
        y, x_coords = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
        center_h, center_w = h // 2, w // 2
        distance = torch.sqrt((y - center_h) ** 2 + (x_coords - center_w) ** 2)

        x_fft = torch.fft.fft2(x)
        x_fft_shift = torch.fft.fftshift(x_fft)

        alpha = alpha_vals.view(-1, *([1] * (x.dim() - 1)))
        cutoff = min(h, w) * (1 - alpha) * 0.5
        hp = (distance.view(1, *([1] * (x.dim() - 3)), h, w) > cutoff).float()

        x_fft_filtered = x_fft_shift * hp
        x_ifft_shift = torch.fft.ifftshift(x_fft_filtered)
        x_filtered = torch.fft.ifft2(x_ifft_shift).real
        return x + alpha * (x_filtered - x)
    elif spatial_dims == 3:
        d, h, w = x.shape[-3:]
        device = x.device
        z, y, x_coords = torch.meshgrid(
            torch.arange(d, device=device),
            torch.arange(h, device=device),
            torch.arange(w, device=device),
            indexing="ij",
        )
        center_d, center_h, center_w = d // 2, h // 2, w // 2
        distance = torch.sqrt((z - center_d) ** 2 + (y - center_h) ** 2 + (x_coords - center_w) ** 2)

        x_fft = torch.fft.fftn(x)
        x_fft_shift = torch.fft.fftshift(x_fft)

        alpha = alpha_vals.view(-1, *([1] * (x.dim() - 1)))
        cutoff = min(d, h, w) * (1 - alpha) * 0.5
        hp = (distance.view(1, *([1] * (x.dim() - 4)), d, h, w) > cutoff).float()

        x_fft_filtered = x_fft_shift * hp
        x_ifft_shift = torch.fft.ifftshift(x_fft_filtered)
        x_filtered = torch.fft.ifftn(x_ifft_shift).real
        return x + alpha * (x_filtered - x)
    else:
        raise NotImplementedError("apply_gibbs_filter supports only 2D or 3D spatial dims")


def generate_polynomial_bias_field(
    spatial_shape: tuple[int, ...], degree: int, coeff_range: tuple[float, float], device: torch.device
) -> torch.Tensor:
    """Generate a 2D or 3D polynomial bias field with random coefficients.

    The field has shape equal to ``spatial_shape`` and values roughly in the range determined by
    ``coeff_range`` and the polynomial basis on the grid [-1, 1].
    """
    rank = len(spatial_shape)
    if rank not in (2, 3):
        raise NotImplementedError("Only 2D or 3D spatial shapes are supported")

    # Number of coefficients for total-degree polynomial basis
    n_coeff = 1
    for k in range(1, rank + 1):
        n_coeff *= int((degree + k) / k)

    coeff = torch.empty(n_coeff, device=device).uniform_(*coeff_range)

    coords = [torch.linspace(-1.0, 1.0, n, device=device) for n in spatial_shape]

    if rank == 2:
        x, y = torch.meshgrid(coords[0], coords[1], indexing="ij")
        terms = []
        for i in range(degree + 1):
            for j in range(degree + 1 - i):
                terms.append(torch.pow(x, i) * torch.pow(y, j))
        field = torch.zeros_like(x)
        for i, term in enumerate(terms):
            if i < len(coeff):
                field += coeff[i] * term
    else:
        x, y, z = torch.meshgrid(coords[0], coords[1], coords[2], indexing="ij")
        terms = []
        for i in range(degree + 1):
            for j in range(degree + 1 - i):
                for k in range(degree + 1 - i - j):
                    terms.append(torch.pow(x, i) * torch.pow(y, j) * torch.pow(z, k))
        field = torch.zeros_like(x)
        for i, term in enumerate(terms):
            if i < len(coeff):
                field += coeff[i] * term

    return field
