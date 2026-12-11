"""Patch embedding PCA RGB visualizer."""

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from typing_extensions import override

from ctfm.visualization.base import BaseVisualizer

__all__ = ["PatchEmbeddingPCARGBVisualizer"]


class PatchEmbeddingPCARGBVisualizer(BaseVisualizer):
    """Visualizer for patch-token embeddings as an RGB image via PCA.

    This visualizer takes patch embeddings arranged on a 2D grid and produces an RGB map
    that highlights dominant variation in the embedding space. The color basis is defined
    by a global PCA over the patch embeddings, ensuring consistent coloring across samples.

    The visualization proceeds in two conceptual stages. First, a foreground mask is
    determined either from a provided mask tensor or by applying a one-dimensional PCA
    over all patch tokens and thresholding the normalized scores. Second, background
    patches are zeroed in feature space and a three-component PCA is applied to obtain
    RGB coordinates for each patch.

    The final output is a tensor of shape (B, 3, H, W), where H and W correspond to the
    inferred patch grid dimensions. Optionally, the output can be upsampled to a target
    spatial resolution for easier visualization.

    Args:
        arg_bindings: Optional mapping from parameter names to context keys.
            Example ``{"patch_tokens": "normalized_patch_tokens", "masks": "masks"}``. Default is :obj:`None`.
        display_name: Custom display name for logging. If None, uses "patch_embedding_pca_rgb". Default is :obj:`None`.
        only_once: If True, visualize each unique sample only once. Default is :obj:`True`.
        num_samples: Maximum number of samples to visualize. Default is :obj:`1`.
        fg_thresh: Threshold on min-max scaled PCA-1D scores for foreground selection. Default is :obj:`0.1`.
        patch_size: Patch size to use for visualization. If None, the patch size is inferred from the data.
            Default is :obj:`None`.
        output_spatial_size: Spatial size to upsample the visualization to. If :obj:`None`, the visualization is
            not upsampled. Default is :obj:`None`.
    """

    def __init__(
        self,
        arg_bindings: dict[str, str] | None = None,
        display_name: str | None = None,
        only_once: bool = False,
        num_samples: int = 1,
        fg_thresh: float = 0.1,
        patch_size: tuple[int, int] | None = None,
        output_spatial_size: tuple[int, int] | None = None,
    ) -> None:
        """Inits :class:`PatchEmbeddingPCARGBVisualizer`.

        Args:
            arg_bindings: Optional mapping from parameter names to context keys.
                Example ``{"patch_tokens": "normalized_patch_tokens", "masks": "masks"}``. Default is :obj:`None`.
            display_name: Custom display name for logging. If None, uses "patch_embedding_pca_rgb". Default is :obj:`None`.
            only_once: If True, visualize each unique sample only once. Default is :obj:`True`.
            num_samples: Maximum number of samples to visualize. Default is :obj:`1`.
            fg_thresh: Threshold on min-max scaled PCA-1D scores for foreground selection. Default is :obj:`0.1`.
            patch_size: Patch size to use for visualization. If None, the patch size is inferred from the data.
                Default is :obj:`None`.
            output_spatial_size: Spatial size to upsample the visualization to. If :obj:`None`, the visualization is
                not upsampled. Default is :obj:`None`.
        """
        super().__init__(
            arg_bindings=arg_bindings, only_once=only_once, num_samples=num_samples, display_name=display_name
        )
        self._fg_thresh = fg_thresh
        self._patch_size = patch_size
        self._output_spatial_size = output_spatial_size

        if not self._arg_bindings:
            self._arg_bindings = {
                "patch_tokens": "normalized_patch_tokens",
                # Optional:
                # "masks": "masks",
                # "patch_h": "patch_h",
                # "patch_w": "patch_w",
                # "image": "data",  # enable if you want patch_size-based inference
            }

    @override
    def _get_default_display_name(self) -> str:
        """Get the default display name.

        Returns:
            The default display name.
        """
        return "patch_embedding_pca_rgb"

    @property
    def fg_thresh(self) -> float:
        """Get the foreground threshold.

        Returns:
            The foreground threshold.
        """
        return self._fg_thresh

    @property
    def patch_size(self) -> tuple[int, int] | None:
        """Get the patch size.

        Returns:
            The patch size.
        """
        return self._patch_size

    def render_visualization(
        self,
        patch_tokens: torch.Tensor,
        masks: torch.Tensor | None = None,
        patch_h: int | None = None,
        patch_w: int | None = None,
        image: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Generate an RGB visualization from patch embeddings.

        Args:
            patch_tokens:
                Patch embeddings with shape :math:`(B, N, D)` or :math:`(N, D)`, where :math:`B` is the batch size,
                :math:`N` is the number of patches, and :math:`D` is the dimension of the patch embeddings.
                Patches will be reshaped to (H, W, D) where H and W are the height and width of the patch grid,
                inferred from the patch_h, patch_w, or image if provided.
            masks:
                Optional foreground mask. Can be provided either as a spatial tensor
                :math:`(B, H, W)` or as a flattened tensor :math:`(B, N)`.
                Default is :obj:`None`.
            patch_h:
                Optional explicit patch grid height.
                Default is :obj:`None`.
            patch_w:
                Optional explicit patch grid width.
                Default is :obj:`None`.
            image:
                Optional image tensor used together with patch_size to infer the patch grid.
                Default is :obj:`None`.
        Returns:
            A tensor of shape :math:`(B, 3, H, W)` containing the PCA-based RGB visualization.
        """
        if patch_tokens.dim() == 2:
            patch_tokens = patch_tokens.unsqueeze(0)
            if image is not None and image.dim() == 3:
                image = image.unsqueeze(0)

        if patch_tokens.dim() != 3:
            raise ValueError(f"Expected patch_tokens (B,N,D) or (N,D), got {tuple(patch_tokens.shape)}")

        if (image is not None and image.dim() > 4) or (masks is not None and masks.dim() > 3):
            image_shape = tuple(image.shape) if image is not None else "N/A"
            mask_shape = tuple(masks.shape) if masks is not None else "N/A"
            raise ValueError(
                f"Expected image (B,C,H,W) or (C,H,W), got {image_shape} or "
                f"masks (B,H,W) or (H,W), got {mask_shape}. Currently not supporting volumes."
            )

        rgb_np = self._generate_batch_pca_rgb(
            patch_tokens=patch_tokens,
            masks=masks,
            patch_h=patch_h,
            patch_w=patch_w,
            image=image,
        )
        rgb_tensor = torch.from_numpy(rgb_np).float()
        if self._output_spatial_size is not None:
            rgb_tensor = F.interpolate(rgb_tensor, size=self._output_spatial_size, mode="bilinear", align_corners=False)
        return rgb_tensor

    def _generate_batch_pca_rgb(
        self,
        patch_tokens: torch.Tensor,  # (B, N, D)
        masks: torch.Tensor | None = None,  # (B,H,W) or (B,N) optional
        patch_h: int | None = None,
        patch_w: int | None = None,
        image: torch.Tensor | None = None,
    ) -> np.ndarray:
        """Generate a batch of PCA RGB visualizations.

        Args:
            patch_tokens:
                Patch embeddings with shape :math:`(B, N, D)` or :math:`(N, D)`.
            masks:
                Optional foreground mask. Can be provided either as a spatial tensor
                :math:`(B, H, W)` or as a flattened tensor :math:`(B, N)`.
                Default is :obj:`None`.
            patch_h:
                Optional explicit patch grid height.
                Default is :obj:`None`.
            patch_w:
                Optional explicit patch grid width.
                Default is :obj:`None`.
            image:
                Optional image tensor used together with patch_size to infer the patch grid.
                Default is :obj:`None`.
        Returns:
            A numpy array of shape :math:`(B, 3, H, W)` containing the PCA-based RGB visualization.
        """
        pt = patch_tokens.detach().cpu().numpy().astype(np.float32, copy=False)  # (B,N,D)
        B, N, D = pt.shape

        H, W = self._infer_patch_hw(
            N,
            masks=masks,
            patch_h=patch_h,
            patch_w=patch_w,
            image=image,
        )

        # ---- 1) Foreground mask: either provided or computed via PCA(1) + threshold
        if masks is not None:
            m = masks.detach().cpu().numpy()
            if m.ndim == 3:
                m = m.reshape(B, -1)
            elif m.ndim != 2:
                raise ValueError(f"Unexpected masks shape: {m.shape}")
            fg_masks = [m[i] > 0.5 for i in range(B)]
        else:
            # PCA(1) on ALL patches across batch, normalize -> threshold -> foreground
            fg_masks, _ = self._make_foreground_masks_pca1d(pt, thresh=self.fg_thresh)

        # guard: if empty, fall back to all-ones (avoid crashing PCA)
        for i in range(B):
            if fg_masks[i].sum() == 0:
                fg_masks[i] = np.ones((N,), dtype=bool)

        # ---- 2) Zero out background in original feature space (D dims)
        # bg_mask is True where we want to zero
        bg_masks = [~fg_masks[i] for i in range(B)]
        pt_masked = pt.copy()
        for i in range(B):
            pt_masked[i, bg_masks[i], :] = 0.0  # background -> zero in D

        # ---- 3) PCA(3) on masked features (fit globally for consistent color basis)
        flat_masked = pt_masked.reshape(B * N, D)  # includes background zeros
        pca3 = PCA(n_components=3)
        coords3 = pca3.fit_transform(flat_masked)  # (B*N, 3)
        coords3 = self._minmax_scale(coords3)  # normalize each component to [0,1]
        coords3 = coords3.reshape(B, N, 3)

        # Optional: force background pixels to 0 in RGB too (keeps maps clean)
        for i in range(B):
            coords3[i, bg_masks[i], :] = 0.0

        # ---- reshape to (B,3,H,W)
        out = np.zeros((B, 3, H, W), dtype=np.float32)
        for i in range(B):
            rgb_flat = coords3[i]  # (N,3)

            if rgb_flat.shape[0] != H * W:
                raise ValueError(
                    f"Patch grid mismatch: inferred H*W={H*W} but N={rgb_flat.shape[0]}. "
                    f"Provide patch_h/patch_w or a spatial mask/image + patch_size."
                )

            rgb_hw3 = rgb_flat.reshape(H, W, 3)
            out[i] = np.transpose(rgb_hw3, (2, 0, 1))

        return out

    def _infer_patch_hw(
        self,
        N: int,
        masks: torch.Tensor | None = None,
        patch_h: int | None = None,
        patch_w: int | None = None,
        image: torch.Tensor | None = None,
    ) -> tuple[int, int]:
        """Infer the patch grid height and width.

        Args:
            N: The number of patches.
            masks: Optional foreground mask. Can be provided either as a spatial tensor
                :math:`(B, H, W)` or as a flattened tensor :math:`(B, N)`.
                Default is :obj:`None`.
            patch_h: Optional explicit patch grid height.
            patch_w: Optional explicit patch grid width.
            image: Optional image tensor used together with patch_size to infer the patch grid.
                Default is :obj:`None`.
        Returns:
            The patch grid height and width.
        """
        # (1) explicit patch grid
        if patch_h is not None and patch_w is not None:
            return int(patch_h), int(patch_w)

        # (2) spatial mask gives patch grid directly
        if masks is not None:
            if masks.dim() == 3:  # (B,H,W)
                return int(masks.shape[1]), int(masks.shape[2])
            if masks.dim() == 2:  # (H,W)
                return int(masks.shape[0]), int(masks.shape[1])

        # (3) patch_size-based inference if we have image spatial size
        if self.patch_size is not None and image is not None:
            ph, pw = self.patch_size

            if image.dim() == 4:  # (B,C,H,W)
                img_h, img_w = int(image.shape[-2]), int(image.shape[-1])
            elif image.dim() == 3:  # (C,H,W)
                img_h, img_w = int(image.shape[-2]), int(image.shape[-1])
            else:
                raise ValueError(f"Unexpected image shape: {tuple(image.shape)}")

            if img_h % ph != 0 or img_w % pw != 0:
                raise ValueError(f"Image size {(img_h, img_w)} is not divisible by patch_size {self.patch_size}.")

            H, W = img_h // ph, img_w // pw
            if H * W != N:
                raise ValueError(
                    f"Inferred patch grid {(H, W)} from image+patch_size gives H*W={H*W}, "
                    f"but patch_tokens has N={N}."
                )
            return H, W

        # (4) sqrt fallback if square
        s = int(np.sqrt(N))
        if s * s == N:
            return s, s

        # (5) can't infer
        raise ValueError(
            f"Cannot infer patch grid from N={N}. "
            f"Provide patch_h/patch_w, or a spatial mask (B,H,W), or bind `image` and set patch_size."
        )

    def _make_foreground_masks_pca1d(
        self, patch_tokens: np.ndarray, thresh: float
    ) -> tuple[list[np.ndarray], np.ndarray]:
        """Make foreground masks from PCA(1) scores.

        Args:
            patch_tokens: Patch embeddings with shape :math:`(B, N, D)`.
            thresh: Threshold on min-max scaled PCA-1D scores for foreground selection.
        Returns:
            The foreground masks and PCA(1) scores.
        """
        B, N, D = patch_tokens.shape
        flat = patch_tokens.reshape(B * N, D)

        fg_pca = PCA(n_components=1)
        scores = fg_pca.fit_transform(flat)  # (B*N,1)
        scores = self._minmax_scale(scores).reshape(B, N)  # (B,N)

        masks = [scores[i] > thresh for i in range(B)]
        return masks, scores

    def _minmax_scale(self, x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
        """Min-max scale a numpy array.

        Args:
            x: The array to scale.
            eps: The epsilon to add to the denominator. Default is :obj:`1e-8`.
        Returns:
            The scaled array.
        """
        x = x.astype(np.float32, copy=False)
        mn = x.min(axis=0, keepdims=True)
        mx = x.max(axis=0, keepdims=True)
        return (x - mn) / np.maximum(mx - mn, eps)
