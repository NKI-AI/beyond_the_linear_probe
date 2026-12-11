"""This module contains the base classes for losses of the CTFM framework.

Contains:
- :class:`LossResult`: used to store loss results (useful for logging and the training loop)
- :class:`CTFMLoss`: base class for CTFM losses
"""

from dataclasses import dataclass

import torch
from typing_extensions import override

from ctfm.common.computable import CTFMComputable, ComputableResultBase

__all__ = ["CTFMLoss", "LossResult"]


@dataclass(slots=True, repr=False)
class LossResult(ComputableResultBase):
    """Result of a loss computation.

    This class is used to store the result of a loss computation.

    Check :class:`ctfm.common.computable.ComputableResultBase` for more details.
    """

    def to_log(self, prefix: str = "", include_unweighted: bool = False) -> dict[str, float]:
        """Return weighted metrics (`total` and `components`) ready for logging.

        Args:
            prefix: The prefix to add to the component names. Default is ``""``.
            include_unweighted: If True, also return unweighted metrics. Default is ``False``.

        Returns:
            The metrics ready for logging.

        Examples:
            >>> a = torch.tensor(0.5, requires_grad=True)
            >>> b = torch.tensor(0.1, requires_grad=True)
            >>> lr = ComputableResultBase.from_components_unweighted({"a": a, "b": b})
            >>> print(lr.to_log())
            {'loss/total': 0.6, 'loss/a': 0.5, 'loss/b': 0.1}
            >>> print(lr.to_log("loss", include_unweighted=True))
            {'loss/total': 0.6, 'loss/a': 0.5, 'loss/b': 0.1,
            'loss_unweighted/total': 0.6, 'loss_unweighted/a': 0.5, 'loss_unweighted/b': 0.1}
            >>> print(lr.to_log("train"))
            {'train/loss/total': 0.6, 'train/loss/a': 0.5, 'train/loss/b': 0.1}
        """
        p = (prefix + "/") if (prefix and not prefix.endswith("/")) else prefix
        log: dict[str, float] = {p + "loss/total": float(self.total.detach().cpu())}
        for k, v in self.components.items():
            log[p + f"loss/{k}"] = float(v.detach().cpu())

        if include_unweighted:
            log[p + "loss_unweighted/total"] = float(self.total_unweighted.detach().cpu())
            for k, v in self.components_unweighted.items():
                log[p + f"loss_unweighted/{k}"] = float(v.detach().cpu())
        return log


class CTFMLoss(CTFMComputable):
    """Base class for CTFM losses.

    Subclasses implement `compute(...)` to return an (unweighted) :class:`LossResult`, and
    `forward(...)` that applies the scalar `multiplier` and returns a (weighted) :class:`LossResult`.

    Attributes:
        multiplier: The scalar multiplier to apply to the computed result. Default is ``1.0``.
        arg_bindings: Argument bindings to map compute parameters to context keys.
            This is useful to be used by third party functions
            to bind the arguments to the compute method. For example, if `arg_bindings` is
            `{"input": "inp1", "target": "tar1"}`, then the compute method will be called as:
            `compute(inp1, tar1)` instead of `compute(input, target)`. Default is :obj:`None`.
        display_name: Custom name for this instance used in logging and display. Default is :obj:`None`.
            This is useful to be used by third party functions to display the name of the computable object.
            If :obj:`None`, the default display name will be used.
            The default display name is the class name without the `"loss"` suffix. Default is :obj:`None`.
    """

    @override
    def _get_default_display_name(self) -> str:
        """Get the default display name by removing `"loss"` suffix.

        Returns:
            The default display name.
        """
        return self.__class__.__name__.lower().replace("loss", "")


if __name__ == "__main__":
    a = torch.tensor(0.5, requires_grad=True)
    b = torch.tensor(0.1, requires_grad=True)
    lr = LossResult.from_components_unweighted({"a": a, "b": b})
    print(lr.__str__() == lr.__repr__())
    print(str(lr))
    print(repr(lr))
    print(str(lr) == repr(lr))
