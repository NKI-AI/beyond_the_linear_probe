"""Computable computation utilities for CTFM framework.

This module provides generalized utilities for computing and aggregating computable objects
(losses and metrics) in a flexible and extensible way.
"""

import inspect
import logging
from collections.abc import Mapping
from typing import Any, Iterable

import torch

from ctfm.common.computable import CTFMComputable, ComputableResultBase
from ctfm.type_aliases import CTFMEnum

__all__ = [
    "bind_kwargs_for_compute",
    "computable_display_name",
    "compute_and_gather",
    "compute_and_sum",
    "MissingComputableType",
    "MissingParamsSkip",
]

logger = logging.getLogger(__name__)


class MissingComputableType(CTFMEnum):
    """Type of handling missing computable inputs."""

    ERROR = "error"
    """Raise an error if a required parameter is missing."""
    SKIP = "skip"
    """Skip the computable if a required parameter is missing."""


class MissingParamsSkip(RuntimeError):
    """Sentinel exception carrying context about skipped computable parameter binding."""

    def __init__(
        self,
        computable_name: str,
        param_name: str,
        ctx_key: str,
        available_keys: list[str],
    ) -> None:
        """Initialize MissingParamsSkip exception.

        Args:
            computable_name: Name of the computable object.
            param_name: Name of the parameter that couldn't be bound.
            ctx_key: Context key that was looked up.
            available_keys: List of available keys in the context.
        """
        super().__init__("__AIFO_CANNOT_BIND_REQUIRED_PARAMS__")
        self.computable_name = computable_name
        self.param_name = param_name
        self.ctx_key = ctx_key
        self.available_keys = available_keys


def computable_display_name(computable: CTFMComputable) -> str:
    """Get a display name for a computable object.

    Prefer a user-provided name, else class name.

    Args:
        computable: The computable object.

    Returns:
        Display name for the computable.
    """
    return getattr(computable, "display_name", getattr(computable, "name", computable.__class__.__name__))


def bind_kwargs_for_compute(
    computable: CTFMComputable,
    context: Mapping[str, Any],
    param_aliases: Mapping[str, str] | None,
    missing: MissingComputableType,
) -> dict[str, Any]:
    """Build kwargs for :meth:`~ctfm.common.computable.CTFMComputable.compute` by matching parameter names
    to keys in ``context``.

    The ``param_aliases`` (per-computable) can map compute-parameter -> context-key.
    The ``missing`` in {:attr:`MissingComputableType.ERROR`,
    :attr:`MissingComputableType.SKIP`} controls behavior if a required param is not found.

    Args:
        computable: The computable object to bind arguments for.
        context: Shared pool of arguments (e.g., ``{"pred": ..., "target": ..., "mask": ...}``).
        param_aliases: Optional mapping from compute parameter names to context keys.
        missing: Behavior when a required parameter is missing. Use
            ``missing`` = :attr:`MissingComputableType.ERROR` to raise, or
            ``missing`` = :attr:`MissingComputableType.SKIP` to skip.

    Returns:
        Keyword arguments ready to pass to :meth:`~ctfm.common.computable.CTFMComputable.compute`.

    Raises:
        KeyError: If ``missing`` = :attr:`MissingComputableType.ERROR` and a required parameter is not found in context.
        MissingParamsSkip: If ``missing`` = :attr:`MissingComputableType.SKIP` and a required parameter is not found.

    Example:
        >>> from ctfm.losses import MAELoss
        >>> loss = MAELoss()
        >>> context = {"pred": torch.tensor([1.0, 2.0, 3.0]), "target": torch.tensor([1.0, 2.0, 3.0])}
        >>> kwargs = bind_kwargs_for_compute(loss, context, None, MissingComputableType.ERROR)
        >>> print(kwargs)
        {'pred': tensor([1., 2., 3.]), 'target': tensor([1., 2., 3.])}
    """
    # We inspect `compute` (not `forward`) to discover the *named* parameters.
    sig = inspect.signature(computable.compute)
    kwargs: dict[str, Any] = {}

    for name, p in sig.parameters.items():
        if name == "self":
            continue
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            # If a computable uses *args/**kwargs, we can't infer positional,
            # but we can still pass extra kwargs (handled here via context filtering).
            # Nothing to do specially; we'll just keep collecting named ones.
            continue

        # Alias mapping (compute-param -> context-key)
        ctx_key = (param_aliases or {}).get(name, name)

        if ctx_key in context:
            kwargs[name] = context[ctx_key]
        else:
            # If parameter has default, it's optional; if not, it's required.
            if p.default is inspect._empty:
                if missing == MissingComputableType.ERROR:
                    raise KeyError(
                        f"{computable.__class__.__name__}.compute: missing required argument "
                        f"'{name}' (looked up as '{ctx_key}')"
                    )
                elif missing == MissingComputableType.SKIP:
                    # Signal to caller that we cannot bind this computable, include details.
                    available_keys = sorted(context.keys())
                    raise MissingParamsSkip(
                        computable_name=computable_display_name(computable),
                        param_name=name,
                        ctx_key=ctx_key,
                        available_keys=available_keys,
                    )
            # else optional -> omit and let default apply
    return kwargs


def compute_and_gather(
    computables: Iterable[CTFMComputable],
    context: Mapping[str, Any],
    *,
    arg_bindings: Mapping[Any, Mapping[str, str]] | None = None,
    missing: MissingComputableType = MissingComputableType.ERROR,
    prefix_components: bool = True,
) -> dict[str, ComputableResultBase]:
    """Execute a heterogeneous set of computable objects and return their results as a dictionary.

    This is useful for metrics where you want to gather all results separately.

    Args:
        computables: The computable objects to evaluate.
        context: Shared pool of arguments (e.g., ``{"pred": ..., "target": ..., "mask": ...}``).
        arg_bindings: Per-computable alias mapping from compute-parameter → context-key.
            The outer key can be:

                * the computable instance,
                * the computable class, or
                * the computable class name as a string.

        missing: How to handle missing parameters.

                * :attr:`MissingComputableType.ERROR`: raise an error if a required parameter is missing.
                * :attr:`MissingComputableType.SKIP`: skip the computable silently.

        prefix_components: If True, prefix each computable's components with its display name.

    Returns:
        Dictionary mapping computable names to their :class:`~ctfm.common.computable.ComputableResultBase` results.

    Raises:
        TypeError: If a computable's :meth:`~ctfm.common.computable.CTFMComputable.forward` does not return
            a :class:`~ctfm.common.computable.ComputableResultBase`.
        KeyError: If ``missing`` = :attr:`MissingComputableType.ERROR` and required parameters cannot be bound.

    Examples:
        .. code-block:: python

            # Example with metrics
            from ctfm.metrics import AccuracyMetric
            metrics = [AccuracyMetric()]
            context = {"pred": predictions, "target": targets}
            results = compute_and_gather(metrics, context)
    """
    arg_bindings = arg_bindings or {}
    skipped_computables = []
    evaluated = {}

    def _resolve_alias_map(computable: CTFMComputable) -> Mapping[str, str] | None:
        """Resolve the alias map for a computable.

        Args:
            computable: The computable to resolve the alias map for.

        Returns:
            The alias map for the computable.
        """
        # Priority: exact instance -> class object -> class name string -> instance attribute
        return (
            arg_bindings.get(computable)
            or arg_bindings.get(computable.__class__)
            or arg_bindings.get(computable.__class__.__name__)
            or getattr(computable, "arg_bindings", None)
        )

    for computable in computables:
        computable_name = computable_display_name(computable)

        try:
            kwargs = bind_kwargs_for_compute(
                computable=computable,
                context=context,
                param_aliases=_resolve_alias_map(computable),
                missing=missing,
            )
        except RuntimeError as e:
            if str(e) == "__AIFO_CANNOT_BIND_REQUIRED_PARAMS__":
                skipped_computables.append(computable_name)
                if isinstance(e, MissingParamsSkip):
                    logger.warning(
                        "Skipping computable %s: missing required parameter '%s' (looked up as '%s'). "
                        "Available context keys=%s. "
                        "Provide this key in the batch/context or set arg_bindings for this computable.",
                        e.computable_name,
                        e.param_name,
                        e.ctx_key,
                        e.available_keys,
                    )
                continue
            raise

        result = computable(**kwargs)
        if not isinstance(result, ComputableResultBase):
            raise TypeError(
                f"{computable.__class__.__name__}.forward: must return ComputableResultBase, got {type(result)}"
            )
        if prefix_components:
            result = result.prefixed(computable_name)
        evaluated[computable_name] = result

    if skipped_computables:
        available_keys = sorted(context.keys())
        logger.warning(
            "No computables evaluated (missing required parameters). Skipped computables=%s. "
            "Available context keys=%s.",
            skipped_computables,
            available_keys,
        )

    return evaluated


def compute_and_sum(
    computables: Iterable[CTFMComputable],
    context: Mapping[str, Any],
    *,
    arg_bindings: Mapping[Any, Mapping[str, str]] | None = None,
    missing: MissingComputableType = MissingComputableType.ERROR,
    prefix_components: bool = True,
) -> ComputableResultBase:
    """Execute a heterogeneous set of computable objects and return the sum of their results.

    This is useful for losses where you want to sum all losses together.

    Executes against a shared context dictionary and returns the sum of their weighted
    :class:`~ctfm.common.computable.ComputableResultBase` objects.

    Args:
        computables: The computable objects to evaluate.
        context: Shared pool of arguments, e.g., ``{"pred": ..., "target": ..., "mask": ...}``.
        arg_bindings: Per-computable alias mapping from compute-parameter → context-key.
            The outer key can be:

                * the computable instance,
                * the computable class, or
                * the computable class name as a string.

        missing: How to handle missing parameters.

                * :attr:`MissingComputableType.ERROR`: raise an error if a required parameter is missing.
                * :attr:`MissingComputableType.SKIP`: skip the computable silently (useful for optional losses).

        prefix_components: If True, prefix each computable's components with its display name.

    Returns:
        The weighted sum of all successfully evaluated computables as a
        :class:`~ctfm.common.computable.ComputableResultBase`.

    Raises:
        TypeError: If a computable's :meth:`~ctfm.common.computable.CTFMComputable.forward` does not return
            a :class:`~ctfm.common.computable.ComputableResultBase`.
        KeyError: If ``missing`` = :attr:`MissingComputableType.ERROR` and required parameters cannot be bound.

    Examples:
        .. code-block:: python

            # Example with losses
            from ctfm.losses import MAELoss, MSELoss
            losses = [MAELoss(), MSELoss()]
            context = {"pred": predictions, "target": targets}
            total_loss = compute_and_sum(losses, context)
    """
    total_result: ComputableResultBase | None = None
    arg_bindings = arg_bindings or {}
    skipped_computables = []
    evaluated_computables = []

    def _resolve_alias_map(computable: CTFMComputable) -> Mapping[str, str] | None:
        """Resolve the alias map for a computable.

        Args:
            computable: The computable to resolve the alias map for.

        Returns:
            The alias map for the computable.
        """
        # Priority: exact instance -> class object -> class name string -> instance attribute
        return (
            arg_bindings.get(computable)
            or arg_bindings.get(computable.__class__)
            or arg_bindings.get(computable.__class__.__name__)
            or getattr(computable, "arg_bindings", None)
        )

    for computable in computables:
        computable_name = computable_display_name(computable)
        try:
            kwargs = bind_kwargs_for_compute(
                computable=computable,
                context=context,
                param_aliases=_resolve_alias_map(computable),
                missing=missing,
            )
        except RuntimeError as e:
            if str(e) == "__AIFO_CANNOT_BIND_REQUIRED_PARAMS__":
                # Couldn't satisfy required args and missing=:attr:`MissingComputableType.SKIP`
                skipped_computables.append(computable_name)
                if isinstance(e, MissingParamsSkip):
                    logger.warning(
                        "Skipping computable %s: missing required parameter '%s' (looked up as '%s'). "
                        "Available context keys=%s. "
                        "Provide this key in the batch/context or set arg_bindings for this computable.",
                        e.computable_name,
                        e.param_name,
                        e.ctx_key,
                        e.available_keys,
                    )
                continue
            raise

        # Call forward(...) to apply multiplier and get a weighted result.
        result = computable(**kwargs)
        if not isinstance(result, ComputableResultBase):
            raise TypeError(
                f"{computable.__class__.__name__}.forward: must return ComputableResultBase, got {type(result)}"
            )

        if prefix_components:
            result = result.prefixed(computable_name)

        total_result = result if total_result is None else (total_result + result)
        evaluated_computables.append(computable_name)

    if skipped_computables:
        available_keys = sorted(context.keys())
        logger.warning(
            "No computables evaluated (due to missing required parameters). Skipped computables=%s. "
            "Available context keys=%s.",
            skipped_computables,
            available_keys,
        )

    if total_result is None:
        logger.warning("No computables evaluated. Returning zero result.")
        zero = torch.tensor(0.0, requires_grad=True)
        return ComputableResultBase.from_unweighted(zero)

    return total_result
