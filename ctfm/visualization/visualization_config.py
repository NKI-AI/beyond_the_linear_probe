"""Visualization configuration for CTFM framework."""

from typing import Literal

from ctfm.config.base import BaseConfig
from ctfm.config.registry import register_config

__all__ = ["ImageVisualizerConfig", "PatchEmbeddingPCARGBVisualizerConfig"]


class VisualizationConfig(BaseConfig):
    """Configuration for Visualization.

    Args:
        arg_bindings: Optional mapping from parameter names to context keys.
            Example ``{"image": "data"}``. Default is :obj:`None`.
        display_name: Custom display name for logging. If None, uses the default display name. Default is :obj:`None`.
        only_once: If True, visualize each unique sample only once. Default is :obj:`True`.
        num_samples: Maximum number of samples to visualize. Default is :obj:`1`.
    """

    arg_bindings: dict[str, str] | None = None
    display_name: str | None = None
    only_once: bool = True
    num_samples: int = 1


@register_config
class ImageVisualizerConfig(VisualizationConfig):
    """Configuration for ImageVisualizer.

    Args:
        name: Must be "image".
        arg_bindings: Optional mapping from parameter names to context keys.
            Example ``{"image": "data"}``. Default is :obj:`None`.
        display_name: Custom display name for logging. If None, uses "image". Default is :obj:`None`.
        only_once: If True, visualize each unique sample only once. Default is :obj:`True`.
        num_samples: Maximum number of samples to visualize. Default is :obj:`1`.
    """

    name: Literal["image"] = "image"


@register_config
class PatchEmbeddingPCARGBVisualizerConfig(VisualizationConfig):
    """Configuration for PatchEmbeddingPCARGBVisualizer.

    Args:
        name: Must be "patch_embedding_pca_rgb".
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

    name: Literal["patch_embedding_pca_rgb"] = "patch_embedding_pca_rgb"
    fg_thresh: float = 0.1
    patch_size: tuple[int, int] | None = None
    output_spatial_size: tuple[int, int] | None = None


VisualizationConfigType = ImageVisualizerConfig | PatchEmbeddingPCARGBVisualizerConfig
