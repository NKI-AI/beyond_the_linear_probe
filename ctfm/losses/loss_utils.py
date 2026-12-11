"""Loss computation utilities for CTFM framework.

This module provides a thin wrapper around the generalized computable utilities
for backward compatibility and type hints specific to losses.
"""

import logging
from collections.abc import Mapping
from typing import Any, Iterable

import torch

from ctfm.common.computable_utils import (
    MissingComputableType,
)
from ctfm.common.computable_utils import (
    bind_kwargs_for_compute as _bind_kwargs_for_compute_generic,
)
from ctfm.common.computable_utils import (
    computable_display_name as _computable_display_name,
)
from ctfm.common.computable_utils import compute_and_sum as _compute_and_sum
from ctfm.losses.base import CTFMLoss, LossResult

__all__ = ["_bind_kwargs_for_compute", "_loss_display_name", "compute_and_sum_losses", "MissingLossType"]

# Logger for backward compatibility with tests (actual logging happens in computable_utils)
logger = logging.getLogger(__name__)


# Type alias for backward compatibility
MissingLossType = MissingComputableType


def _bind_kwargs_for_compute(
    loss: CTFMLoss,
    context: Mapping[str, Any],
    param_aliases: Mapping[str, str] | None,
    missing: MissingLossType,
) -> dict[str, Any]:
    """Build kwargs for :meth:`~ctfm.losses.base.CTFMLoss.compute` by matching parameter names to keys
    in ``context``.

    Thin wrapper around :func:`~ctfm.common.computable_utils.bind_kwargs_for_compute` for backward compatibility.

    Args:
        loss: The loss function to bind arguments for.
        context: Shared pool of arguments (e.g., ``{"pred": ..., "target": ..., "mask": ...}``).
        param_aliases: Optional mapping from compute parameter names to context keys.
        missing: Behavior when a required parameter is missing.

    Returns:
        Keyword arguments ready to pass to :meth:`~ctfm.losses.base.CTFMLoss.compute`.

    Raises:
        KeyError: If ``missing`` = :attr:`MissingLossType.ERROR` and a required parameter is not found in context.
        RuntimeError: If ``missing`` = :attr:`MissingLossType.SKIP` and a required parameter is not found.
    """
    return _bind_kwargs_for_compute_generic(loss, context, param_aliases, missing)


def _loss_display_name(loss: CTFMLoss) -> str:
    """Get a display name for a loss function.

    Prefer a user-provided name, else class name.

    Args:
        loss: The loss module.

    Returns:
        Display name for the loss.
    """
    return _computable_display_name(loss)


def compute_and_sum_losses(
    losses: Iterable[CTFMLoss],
    context: Mapping[str, Any],
    *,
    arg_bindings: Mapping[Any, Mapping[str, str]] | None = None,
    missing: MissingLossType = MissingLossType.ERROR,
    prefix_components: bool = True,
) -> LossResult:
    """Execute a heterogeneous set of :class:`~ctfm.losses.base.CTFMLoss` modules.

    Executes against a shared context dictionary and returns the sum of their weighted
    :class:`~ctfm.losses.base.LossResult` objects.

    Args:
        losses: The loss modules to evaluate. Each module's :meth:`~ctfm.losses.base.CTFMLoss.forward`
            is called.
        context: Shared pool of arguments, e.g., ``{"pred": ..., "target": ..., "mask": ...}``.
        arg_bindings: Per-loss alias mapping from compute-parameter → context-key.
            The outer key can be:

                * the loss instance,
                * the loss class, or
                * the loss class name as a string.

        missing: How to handle missing parameters.

                * :attr:`MissingLossType.ERROR`: raise an error if a required parameter is missing.
                * :attr:`MissingLossType.SKIP`: skip the loss silently (useful for optional losses).

        prefix_components: If True, prefix each loss's components with its display name.

    Returns:
        The weighted sum of all successfully evaluated losses as a :class:`~ctfm.losses.base.LossResult`.

    Raises:
        TypeError: If a loss's :meth:`~ctfm.losses.base.CTFMLoss.forward` does not return
            a :class:`~ctfm.losses.base.LossResult`.
        KeyError: If ``missing`` = :attr:`MissingLossType.ERROR` and required parameters cannot be bound.

    Examples:
        .. code-block:: python

            # Example arg_bindings; keys may be instances, classes, or class-name strings.
            arg_bindings = {
                "DiceLoss": {"pred": "logits", "target": "y"},
                "my_triplet_loss_instance": {"embeddings": "z", "labels": "y"},
            }
    """
    result = _compute_and_sum(
        computables=losses,
        context=context,
        arg_bindings=arg_bindings,
        missing=missing,
        prefix_components=prefix_components,
    )

    # Ensure we return a LossResult
    if not isinstance(result, LossResult):
        # Convert ComputableResultBase to LossResult
        return LossResult(
            total_unweighted=result.total_unweighted,
            total=result.total,
            components_unweighted=result.components_unweighted,
            components=result.components,
        )

    return result
