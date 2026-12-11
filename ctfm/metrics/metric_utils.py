"""Metric computation utilities for CTFM framework.

This module provides a thin wrapper around the generalized computable utilities
for backward compatibility and type hints specific to metrics.
"""

from collections.abc import Mapping
from typing import Any, Iterable

from ctfm.common.computable_utils import (
    MissingComputableType,
)
from ctfm.common.computable_utils import compute_and_gather as _compute_and_gather
from ctfm.metrics.base import CTFMMetric, MetricResult

__all__ = ["compute_and_gather_metrics", "MissingMetricType"]


# Type alias for backward compatibility
MissingMetricType = MissingComputableType


def compute_and_gather_metrics(
    metrics: Iterable[CTFMMetric],
    context: Mapping[str, Any],
    *,
    arg_bindings: Mapping[Any, Mapping[str, str]] | None = None,
    missing: MissingMetricType = MissingMetricType.ERROR,
    prefix_components: bool = True,
) -> dict[str, MetricResult]:
    """Execute a heterogeneous set of metrics and return their results.

    Args:
        metrics: The metric modules to evaluate.
        context: Shared pool of arguments, e.g., ``{"pred": ..., "target": ...}``.
        arg_bindings: Per-metric alias mapping from compute-parameter → context-key.
            The outer key can be:

                * the metric instance,
                * the metric class, or
                * the metric class name as a string.

        missing: How to handle missing parameters.

                * :attr:`MissingMetricType.ERROR`: raise an error if a required parameter is missing.
                * :attr:`MissingMetricType.SKIP`: skip the metric silently.

        prefix_components: If True, prefix each metric's components with its display name.

    Returns:
        Dictionary mapping metric names to their :class:`~ctfm.metrics.base.MetricResult` objects.

    Raises:
        TypeError: If a metric's :meth:`~ctfm.metrics.base.CTFMMetric.forward` does not return
            a :class:`~ctfm.metrics.base.MetricResult`.
        KeyError: If ``missing`` = :attr:`MissingMetricType.ERROR` and required parameters cannot be bound.

    Examples:
        .. code-block:: python

            from ctfm.metrics import AccuracyMetric
            metrics = [AccuracyMetric()]
            context = {"pred": predictions, "target": targets}
            results = compute_and_gather_metrics(metrics, context)
    """
    return _compute_and_gather(
        computables=metrics,
        context=context,
        arg_bindings=arg_bindings,
        missing=missing,
        prefix_components=prefix_components,
    )  # type: ignore
