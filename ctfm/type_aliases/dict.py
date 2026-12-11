"""Dictionary type aliases for the CTFM framework."""

from typing import Any, TypeAlias

import torch

__all__ = ["AnyDict", "TensorDict", "TensorOrAnyDict"]

TensorDict: TypeAlias = dict[str, torch.Tensor]
"""Dictionary whose values are all tensors."""

AnyDict: TypeAlias = dict[str, Any]
"""Generic dictionary that can contain any type."""

TensorOrAnyDict: TypeAlias = dict[str, torch.Tensor | Any]
"""Either a tensor-only dict or an unconstrained dict."""
