"""This module contains the base classes for metrics of the CTFM framework.

Contains:
- :class:`MetricResult`: used to store metric results (useful for logging and the training loop)
- :class:`CTFMMetric`: base class for CTFM metrics
"""

from dataclasses import dataclass

from typing_extensions import override

from ctfm.common.computable import CTFMComputable, ComputableResultBase

__all__ = ["CTFMMetric", "MetricResult"]


@dataclass(slots=True, repr=False)
class MetricResult(ComputableResultBase):
    """Result of a metric computation.

    This class is used to store the result of a metric computation.

    Check :class:`ctfm.common.computable.ComputableResultBase` for more details.
    """

    def to_log(self, prefix: str = "") -> dict[str, float]:

        p = (prefix + "/") if (prefix and not prefix.endswith("/")) else prefix
        log: dict[str, float] = {}
        for k, v in self.components.items():
            log[p + f"metric/{k}"] = float(v.detach().cpu())
        return log


class CTFMMetric(CTFMComputable):
    """Base class for CTFM metrics.

    Subclasses implement `compute(...)` to return an (unweighted) :class:`MetricResult`.

    Attributes:
        multiplier: The scalar multiplier to apply to the computed metric. Default is ``1.0``.
        arg_bindings: Argument bindings to map compute parameters to context keys.
            This is useful to be used by third party functions
            to bind the arguments to the compute method. For example, if `arg_bindings` is
            `{"input": "inp1", "target": "tar1"}`, then the compute method will be called as:
            `compute(inp1, tar1)` instead of `compute(input, target)`.
        display_name: Custom name for this instance used in logging and display. Default is :obj:`None`.
            This is useful to be used by third party functions to display the name of the computable object.
            If :obj:`None`, the default display name will be used.
            The default display name is the class name without the `"metric"` suffix. Default is :obj:`None`.
    """

    @override
    def _get_default_display_name(self) -> str:
        """Get the default display name by removing 'metric' suffix.

        Returns:
            The default display name.
        """
        return self.__class__.__name__.lower().replace("metric", "")
