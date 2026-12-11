"""Visualization utilities for CTFM framework.

This module provides base classes and implementations for generating visualizations
during validation and inference.
"""

from ctfm.visualization.base import BaseVisualizer
from ctfm.visualization.image import ImageVisualizer
from ctfm.visualization.patch_embedding_pca_rgb import (
    PatchEmbeddingPCARGBVisualizer,
)

__all__ = [
    "BaseVisualizer",
    "ImageVisualizer",
    "PatchEmbeddingPCARGBVisualizer",
]
