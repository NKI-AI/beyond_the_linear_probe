"""Tensor type aliases for the CTFM framework."""

import torch

__all__ = ["TensorOrNone"]


TensorOrNone = torch.Tensor | None
"""Tensor or None."""
