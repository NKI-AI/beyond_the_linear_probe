"""Validation utilities for CTFM."""

import logging
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch
from torch.utils.data import DataLoader

from ctfm.inference.inferencer import Inferencer
from ctfm.losses.base import CTFMLoss, LossResult
from ctfm.metrics.base import CTFMMetric, MetricResult

logger = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    metrics: MetricResult | None = None
    """Average metrics computed during validation."""
    metrics_all: dict[str, dict[str, float]] | None = None
    """All metrics computed during validation.

    Example: ``{'sample_name': {'metric/metric1': v1, 'metric/metric2': v2}, ...}``
    """
    losses: LossResult | None = None
    """Average losses computed during validation."""
    losses_all: dict[str, dict[str, float]] | None = None
    """All losses computed during validation.

    Example: ``{'sample_name': {'loss/total': v, 'loss/loss1': v1, ...}, ...}``
    """
    total_loss: torch.Tensor | None = None
    """Average total loss computed during validation."""
    visualizations: dict[str, Any] | None = None
    """Visualizations computed during validation."""
    per_case_records: list[dict[str, Any]] | None = None
    """Per-case records for export hooks (classification-style)."""


class Validator(Inferencer):
    """Validation runner that extends Inferencer.

    Special case of Inferencer specifically for validation during training.
    Owned by Trainer and delegates validation logic.

    Note: Fabric is NOT passed to the constructor. It should be set later via
    the fabric property, following the pattern established by Trainer/Inferencer.
    """

    def __init__(
        self,
        forward_fn: Callable[[dict[str, Any], int | None], dict[str, Any]] | None = None,
        loss_fn: Sequence[CTFMLoss] | None = None,
        metrics: Sequence[CTFMMetric] | None = None,
        visualizations: Any | None = None,
    ) -> None:
        """Initialize Validator.

        Args:
            forward_fn: Trainer's forward pass function to use for validation.
                It should include the forward pass of the main model and the additional models (if any).
            loss_fn: Optional losses to compute during validation
            metrics: Optional metrics to compute during validation
            visualizations: Optional visualization settings/function
        """
        super().__init__(
            data=None,  # Pass data to parent (None for validator in trainer context)
            losses=loss_fn or [],
            metrics=metrics or [],
            visualizations=visualizations or [],
        )
        self._forward_fn = forward_fn
        # Persistent tracking for only_once visualizers across validation runs
        self._visualized_visualizers: set[int] = set()  # Track which visualizers have been used

    @property
    def forward_fn(self) -> Callable[[dict[str, Any], int | None], dict[str, Any]]:
        """Get the forward function.

        Returns:
            The forward function.
        """
        if self._forward_fn is None:
            raise ValueError("Forward function (forward_fn) is not set. Set `validator.forward_fn = ...`.")
        return self._forward_fn

    @forward_fn.setter
    def forward_fn(self, value: Callable[[dict[str, Any], int | None], dict[str, Any]]):
        """Set the forward function.

        Args:
            value: The forward function.
        """
        self._forward_fn = value

    def _forward_pass(self, batch: dict[str, Any], iteration: int | None = None) -> dict[str, Any]:
        """Override forward pass to use trainer's forward logic.

        Args:
            batch: Input batch
            iteration: Current iteration (usually None for validation)

        Returns:
            Model outputs from trainer's forward pass
        """
        return self.forward_fn(batch, iteration)

    def validate(self, val_dataloaders: list[DataLoader]) -> ValidationResult:
        """Run validation on the provided dataloaders.

        Args:
            val_dataloaders: List of validation dataloaders

        Returns:
            ValidationResult containing metrics, loss, and visualizations
        """
        result = super().infer(dataloaders=val_dataloaders)  # Uses overridden _forward_pass

        # Use start parameter to ensure sum returns MetricResult, not Literal[0]
        metrics_values = list(result.mean_metrics.values()) if result.mean_metrics else []
        metrics_sum = (
            sum(metrics_values, start=MetricResult.from_unweighted(torch.tensor(0.0))) if metrics_values else None
        )

        # Build metrics_all with proper type handling
        metrics_all_dict: dict[str, dict[str, float]] | None = None
        if result.metrics is not None:
            metrics_all_dict = {}
            for p, metric_dict in result.metrics.items():
                if metric_dict is not None:
                    values_list = list(metric_dict.values())
                    if values_list:
                        summed = values_list[0]
                        for v in values_list[1:]:
                            summed = summed + v
                        metrics_all_dict[p] = summed.to_log()

        losses_all_dict: dict[str, dict[str, float]] | None = None
        if result.losses is not None:
            losses_all_dict = {p: v.to_log() for p, v in result.losses.items() if v is not None}

        return ValidationResult(
            metrics=metrics_sum,
            metrics_all=metrics_all_dict,
            losses=result.mean_losses if result.mean_losses is not None else None,
            losses_all=losses_all_dict,
            total_loss=result.mean_losses.total if result.mean_losses is not None else None,
            visualizations=result.visualizations if result.visualizations is not None else None,
            per_case_records=result.per_case_records if result.per_case_records is not None else None,
        )
