"""Spatial functional utilities for CTFM."""

import math

import torch

__all__ = [
    "bilinear_interpolate",
    "flatten_to_dims",
    "random_resized_crop_2d3d",
    "sample_2d_crop_boxes",
    "sample_contiguous_depth_slices",
    "unflatten_from_dims",
]


def flatten_to_dims(x: torch.Tensor, spatial_ndims: int) -> tuple[torch.Tensor, tuple[int, ...]]:
    """Flattens all leading (non-channel, non-spatial) dimensions into a single batch-like dimension.

    Args:
        x: Tensor of shape :math:`(N, C, \\ast \\text{lead_dims}, \\ast \\text{spatial})` where
            :math:`N` is the number of items in the batch and :math:`\\ast \\text{lead_dims}` are the leading dimensions
            that are not channel or spatial.
        spatial_ndims: Number of trailing spatial dimensions to preserve.

    Returns:
        Tuple containing
          - Flattened tensor of shape :math:`(B, C, \\ast \\text{spatial})` where :math:`B` is the number of items in
            the resulting batch.
          - Tuple of the leading dims :math:`(N, \\ast \\text{lead_dims})` needed for unflattening.

    Raises:
        ValueError: If ``spatial_ndims < 1`` or ``x.ndim < 2 + spatial_ndims``.


    Example:
        >>> x = torch.rand(3, 2, 33, 64, 32) # (B, C, D, H, W)
        >>> x_flat, lead_shape = flatten_to_dims(x, 1)
        >>> print(x_flat.shape, lead_shape) # torch.Size([6336, 2, 32]) (3, 33, 64)
        >>> x_flat, lead_shape = flatten_to_dims(x, 2)
        >>> print(x_flat.shape, lead_shape) # torch.Size([99, 2, 64, 32]) (3, 33)
        >>> x_flat, lead_shape = flatten_to_dims(x, 3)
        >>> print(x_flat.shape, lead_shape) # torch.Size([3, 2, 33, 64, 32]) (3,)

        >>> y = torch.rand(7, 4, 11, 141, 33, 123) # (B, C, T, D, H, W)
        >>> y_flat, lead_shape = flatten_to_dims(y, 2)
        >>> print(y_flat.shape, lead_shape) # torch.Size([10857, 4, 33, 123]) (7, 11, 141)
        >>> y_flat, lead_shape = flatten_to_dims(y, 3)
        >>> print(y_flat.shape, lead_shape) # torch.Size([77, 4, 141, 33, 123]) (7, 11)
    """
    if spatial_ndims < 1:
        raise ValueError(f"spatial_ndims must be >= 1, got {spatial_ndims}")
    if x.ndim < 2 + spatial_ndims:
        raise ValueError(f"Input shape {tuple(x.shape)} too small for spatial_ndims={spatial_ndims}")

    B, C = x.shape[:2]
    lead_shape = x.shape[2 : x.ndim - spatial_ndims]
    spatial_shape = x.shape[-spatial_ndims:]

    prefix_shape = (B, *lead_shape)
    flat_dim = math.prod(prefix_shape)

    x_flat = x.reshape(flat_dim, C, *spatial_shape)
    return x_flat, prefix_shape


def unflatten_from_dims(x_flat: torch.Tensor, lead_shape: tuple[int, ...]) -> torch.Tensor:
    """Reverses :func:`flatten_to_dims`.

    Args:
        x_flat: Tensor of shape :math:`(B, C, \\ast \\text{spatial})`
        lead_shape: tuple of the original leading dims :math:`(N, \\ast \\text{lead_dims})`

    Returns:
        Tensor of shape :math:`(N, C, \\ast \\text{lead_dims}, \\ast \\text{spatial})`

    Example:
        >>> y = torch.rand(7, 4, 11, 141, 33, 123)
        >>> y_flat, lead_shape = flatten_to_dims(y, 2)
        >>> print(y_flat.shape, lead_shape) # torch.Size([10857, 4, 33, 123]) (7, 11, 141)
        >>> unflattened = unflatten_from_dims(y_flat, lead_shape)
        >>> assert torch.allclose(y, unflattened)
    """
    if len(lead_shape) < 1:
        raise ValueError("`lead_shape` must include at least the original batch dim `B`.")

    N, C, *spatial_shape = x_flat.shape
    expected_N = math.prod(lead_shape)
    if N != expected_N:
        raise ValueError(f"Mismatched flattening: expected {expected_N} but got {N}")

    B = lead_shape[0]
    extra_lead = lead_shape[1:]
    return x_flat.reshape(B, C, *extra_lead, *spatial_shape)


def bilinear_interpolate(input: torch.Tensor, grid: torch.Tensor, align_corners: bool = False) -> torch.Tensor:
    """Manually perform bilinear interpolation on an input tensor given a normalized grid.

    Args:
        input: Tensor of shape ``(N, C, H, W)``.
        grid: Tensor of shape ``(N, H_out, W_out, 2)`` with normalized coordinates in ``[-1, 1]``.
        align_corners: Whether to align corners (False by default).

    Returns:
        A tensor of shape ``(N, C, H_out, W_out)`` resulting from bilinear interpolation.
    """
    N, _, H, W = input.shape
    H_out, W_out = grid.shape[1:3]

    if align_corners:
        ix = (grid[..., 0] + 1) * (W - 1) / 2
        iy = (grid[..., 1] + 1) * (H - 1) / 2
    else:
        ix = ((grid[..., 0] + 1) * W - 1) / 2
        iy = ((grid[..., 1] + 1) * H - 1) / 2

    ix0 = torch.floor(ix).long()
    iy0 = torch.floor(iy).long()
    ix1 = ix0 + 1
    iy1 = iy0 + 1

    wx = ix - ix0.float()
    wy = iy - iy0.float()
    w00 = (1 - wx) * (1 - wy)
    w01 = (1 - wx) * wy
    w10 = wx * (1 - wy)
    w11 = wx * wy

    mask00 = ((ix0 >= 0) & (ix0 < W) & (iy0 >= 0) & (iy0 < H)).float()
    mask01 = ((ix0 >= 0) & (ix0 < W) & (iy1 >= 0) & (iy1 < H)).float()
    mask10 = ((ix1 >= 0) & (ix1 < W) & (iy0 >= 0) & (iy0 < H)).float()
    mask11 = ((ix1 >= 0) & (ix1 < W) & (iy1 >= 0) & (iy1 < H)).float()

    ix0_clamped = torch.clamp(ix0, 0, W - 1)
    iy0_clamped = torch.clamp(iy0, 0, H - 1)
    ix1_clamped = torch.clamp(ix1, 0, W - 1)
    iy1_clamped = torch.clamp(iy1, 0, H - 1)

    batch_indices = torch.arange(N, device=input.device).view(N, 1, 1).expand(N, H_out, W_out)
    input_perm = input.permute(0, 2, 3, 1)

    Ia = input_perm[batch_indices, iy0_clamped, ix0_clamped, :]
    Ib = input_perm[batch_indices, iy1_clamped, ix0_clamped, :]
    Ic = input_perm[batch_indices, iy0_clamped, ix1_clamped, :]
    Id = input_perm[batch_indices, iy1_clamped, ix1_clamped, :]

    Ia = Ia * mask00.unsqueeze(-1)
    Ib = Ib * mask01.unsqueeze(-1)
    Ic = Ic * mask10.unsqueeze(-1)
    Id = Id * mask11.unsqueeze(-1)

    w00 = w00.unsqueeze(-1)
    w01 = w01.unsqueeze(-1)
    w10 = w10.unsqueeze(-1)
    w11 = w11.unsqueeze(-1)

    output = Ia * w00 + Ib * w01 + Ic * w10 + Id * w11
    output = output.permute(0, 3, 1, 2)
    return output


def sample_2d_crop_boxes(
    batch_size: int,
    heights: torch.Tensor,
    widths: torch.Tensor,
    scale: tuple[float, float],
    ratio: tuple[float, float],
    device: torch.device,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample per-item 2D crop boxes :math:`(x_1, y_1, x_2, y_2)` for :math:`H \\times W` given area-scale and aspect-ratio ranges.

    Inputs must be per-item *true* spatial sizes (unpadded) for the last two spatial dims.

    Args:
        batch_size: Number of items N (must equal ``len(heights) == len(widths)``).
        heights: Tensor ``(N,)`` with H per item.
        widths: Tensor ``(N,)`` with W per item.
        scale: Area scale range for crops in ``(0, 1]`` (applied to :math:`H \\times W`).
        ratio: Aspect ratio range :math:`(W/H)`.
        device: Target device for sampling.
        generator: Optional :class:`torch.Generator` for reproducible randomness.

    Returns:
        Tensor of shape ``(N, 4)`` with integer crop boxes :math:`(x_1, y_1, x_2, y_2)` in input pixel coordinates.

    Raises:
        ValueError: If input lengths mismatch or if ``scale[0] >= scale[1]`` or ``ratio[0] >= ratio[1]``.

    Note:
        - Boxes are clamped so they never exceed image bounds :math:`(0, H) \\times (0, W)`.
        - Areas are sampled uniformly over the given interval; ratios are sampled log-uniformly to reduce bias.
    """
    if heights.shape[0] != batch_size or widths.shape[0] != batch_size:
        raise ValueError(
            f"sample_2d_crop_boxes: expected heights/widths with length {batch_size}, "
            f"got {heights.shape[0]} and {widths.shape[0]}"
        )

    scales = torch.empty(batch_size, device=device).uniform_(scale[0], scale[1], generator=generator)
    # logarithms taken to avoid biased uniform
    ratios = torch.exp(
        torch.empty(batch_size, device=device).uniform_(math.log(ratio[0]), math.log(ratio[1]), generator=generator)
    )
    target_areas = heights * widths * scales

    crop_widths = (torch.sqrt(target_areas * ratios)).round().long()
    crop_heights = (torch.sqrt(target_areas / ratios)).round().long()
    # make sure we're not cropping outside of boundaries
    crop_heights = torch.minimum(crop_heights, heights)
    crop_widths = torch.minimum(crop_widths, widths)

    # calculate coordinates
    max_x = (widths - crop_widths).clamp(min=0)
    max_y = (heights - crop_heights).clamp(min=0)
    x1 = (torch.rand(batch_size, device=device, generator=generator) * max_x).long()
    y1 = (torch.rand(batch_size, device=device, generator=generator) * max_y).long()

    return torch.stack([x1.float(), y1.float(), (x1 + crop_widths).float(), (y1 + crop_heights).float()], dim=1)


def sample_contiguous_depth_slices(
    input_tensor: torch.Tensor, out_d_dim: int, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Sample a contiguous block of depth slices per item (no interpolation in D).

    Args:
        input_tensor: Tensor of shape ``(B, C, D, H, W)``.
        out_d_dim: Number of slices to keep (``1 <= out_d_dim <= D``).
        generator: Optional :class:`torch.Generator` for reproducible randomness.

    Returns:
        Tensor of shape ``(B, C, out_d_dim, H, W)`` containing per-item contiguous depth blocks.

    Raises:
        ValueError: If ``out_d_dim > D``.
    """
    B, _, D, _, _ = input_tensor.shape
    if out_d_dim > D:
        raise ValueError(
            f"Requested depth dimension is larger than actual depth. Input shape: '{input_tensor.shape}'"
            f", crop depth: '{out_d_dim}'"
        )

    max_start = D - out_d_dim
    start_depth_tensor = torch.randint(
        0, max_start + 1, (B,), device=input_tensor.device, generator=generator
    )  # different random start for each batch item

    batch_idx = torch.arange(B, device=input_tensor.device)
    depth_idx = torch.arange(out_d_dim, device=input_tensor.device)
    depth_indices = (start_depth_tensor[:, None] + depth_idx[None, :]).view(B, out_d_dim)
    # need to permute due to torch's advanced indexing broadcasting
    selected_tensor = input_tensor[batch_idx[:, None], :, depth_indices, :, :].permute(0, 2, 1, 3, 4)

    return selected_tensor


def random_resized_crop_2d3d(
    data: torch.Tensor,
    crop_boxes: torch.Tensor,
    output_size: tuple[int, int] | tuple[int, int, int],
    align_corners: bool = False,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Apply a per-item 2D crop in (H, W) followed by bilinear resize to ``output_size``; for 3D inputs, optionally
    sub-sample a contiguous depth block when ``D_out < D`` (no interpolation along D).

    Accepted shapes:
        - 2D: ``data.shape == (B, C, H, W)`` with ``output_size == (H_out, W_out)``
        - 3D: ``data.shape == (B, C, D, H, W)`` with ``output_size == (H_out, W_out)`` (keeps D)
            or ``(D_out, H_out, W_out)``

    Args:
        data: 4D or 5D tensor as above.
        crop_boxes: Tensor ``(B, 4)`` with integer :math:`(x_1, y_1, x_2, y_2)` per item in input pixel coords.
        output_size: Target size (see accepted shapes). Must be a tuple of length 2 for 2D or 3 for 3D.
        align_corners: Passed to bilinear interpolation for the :math:`H \\times W` resize. Default is ``False``.
        generator: Optional :class:`torch.Generator` for reproducible randomness.

    Returns:
        Tensor of shape
            - 2D → ``(B, C, H_out, W_out)``, or
            - 3D → ``(B, C, D_out, H_out, W_out)`` (with ``D_out = D`` if only ``(H_out, W_out)`` was provided)

    Raises:
        ValueError: On shape/rank mismatches.
    """
    ndim = data.ndim
    if ndim not in (4, 5):
        raise ValueError(f"random_resized_crop_2d3d: expected (B, C, H, W) or (B, C, D, H, W), got {tuple(data.shape)}")

    if ndim == 4:
        if len(output_size) != 2:
            raise ValueError(
                f"random_resized_crop_2d3d: 2D input requires output_size=(H_out, W_out), got {output_size}"
            )
        data = data.unsqueeze(2)  # (B, C, 1, H, W) for unified handling
    else:
        if len(output_size) not in (2, 3):
            raise ValueError(
                f"random_resized_crop_2d3d: 3D input requires output_size=(H_out, W_out) or (D_out, H_out, W_out), "
                f"got {output_size}"
            )

    B, C, D, H, W = data.shape

    if ndim == 4:
        D_out, H_out, W_out = 1, output_size[0], output_size[1]
    else:
        output_list = list(output_size)
        if len(output_list) == 3:
            D_out, H_out, W_out = int(output_list[0]), int(output_list[1]), int(output_list[2])
        else:
            D_out, H_out, W_out = D, output_size[0], output_size[1]

    if D_out != D:
        data = sample_contiguous_depth_slices(data, D_out, generator=generator)

    # Create grid
    # Grid for target H_out x W_out, normalized to [-1, 1]
    xs = torch.linspace(-1, 1, W_out, device=data.device)
    ys = torch.linspace(-1, 1, H_out, device=data.device)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    base_grid = torch.stack([grid_x, grid_y], dim=-1)  # (H_out, W_out, 2)
    base_grid = base_grid.unsqueeze(0).expand(B, -1, -1, -1)  # (N, H_out, W_out, 2)

    x1 = crop_boxes[:, 0].view(B, 1, 1)
    y1 = crop_boxes[:, 1].view(B, 1, 1)
    x2 = crop_boxes[:, 2].view(B, 1, 1)
    y2 = crop_boxes[:, 3].view(B, 1, 1)

    # Convert pixel boxes to normalized sampling grid
    w_scale = (x2 - x1) / (2 * W)
    h_scale = (y2 - y1) / (2 * H)
    w_offset = (x1 + x2) / (2 * W)
    h_offset = (y1 + y2) / (2 * H)

    # transform grid, note this maps it within [0,1]
    grid_x = base_grid[..., 0] * w_scale + w_offset
    grid_y = base_grid[..., 1] * h_scale + h_offset

    # Back to [-1,1]
    grid_x = grid_x * 2 - 1
    grid_y = grid_y * 2 - 1
    grid = torch.stack([grid_x, grid_y], dim=-1)

    # Collapse (C, D_out) to channels for 2D bilinear interpolation over HxW
    data_2d = data.reshape(B, C * D_out, H, W)
    out_2d = bilinear_interpolate(data_2d, grid, align_corners=align_corners)
    out = out_2d.reshape(B, C, D_out, H_out, W_out)

    if ndim == 4:
        out = out.squeeze(2)  # (B, C, H_out, W_out)
    return out
