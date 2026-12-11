"""Base class for computable objects (losses and metrics) in CTFM."""

import inspect
import logging
from dataclasses import dataclass, field
from typing import Any, Self

import torch
import torch.nn as nn

from ctfm.utils.introspection import own_init_params

__all__ = ["CTFMComputable"]

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ComputableResultBase:
    """Stores both weighted and unweighted views."""

    total_unweighted: torch.Tensor
    """The unweighted scalar BEFORE any multiplier."""
    total: torch.Tensor
    """The weighted scalar AFTER multiplier (what you backprop & log)."""
    components_unweighted: dict[str, torch.Tensor] = field(default_factory=dict)
    """The unweighted components BEFORE multiplier."""
    components: dict[str, torch.Tensor] = field(default_factory=dict)
    """The weighted components AFTER multiplier (what you log)."""

    # ---------- constructors ----------
    @classmethod
    def from_unweighted(cls, total: torch.Tensor, components: dict[str, torch.Tensor] | None = None) -> Self:
        """Build from an unweighted scalar + its unweighted components (optional).

        Args:
            total: The unweighted scalar.
            components: The unweighted components.

        Returns:
            The loss result with the unweighted scalar and components.

        Examples:
            Example 1
                >>> a = torch.tensor(0.5, requires_grad=True)
                >>> b = torch.tensor(0.5, requires_grad=True)
                >>> total = a + b
                >>> lr = ComputableResultBase.from_unweighted(total, {"a": a, "b": b})
                >>> lr
                ComputableResultBase(
                    total_unweighted: tensor(1.0, requires_grad=True)
                    total: tensor(1.0, requires_grad=True)
                    components_unweighted: {'a': tensor(0.5000, requires_grad=True), 'b': tensor(0.5000, requires_grad=True)}
                    components: {'a': tensor(0.5000, requires_grad=True), 'b': tensor(0.5000, requires_grad=True)}
                )

            Example 2
                >>> a = torch.tensor(0.5, requires_grad=True)
                >>> b = torch.tensor(0.5, requires_grad=True)
                >>> total = torch.tensor(0.9)
                >>> lr = ComputableResultBase.from_unweighted(total, {"a": a, "b": b})
                ...
                ValueError: Total and components do not sum to the same value
        """
        comps = dict(components or {})
        if comps:
            comps_sum = sum(comps.values(), start=total.new_zeros(()))
            if not torch.isclose(total, comps_sum):
                # If nan torch.isclose(nan, nan) returns False
                if total.isnan() and comps_sum.isnan():
                    logger.warning("Total and components have NaN values")
                else:
                    raise ValueError("Total and components do not sum to the same value")
        return cls(
            total_unweighted=total,
            total=total,  # same until .scaled() is applied
            components_unweighted=comps,
            components=comps,  # same until .scaled()
        )

    @classmethod
    def from_components_unweighted(cls, components: dict[str, torch.Tensor]) -> Self:
        """Create a ComputableResultBase from a dictionary of unweighted components.

        It will sum the components and create a ComputableResultBase with the total.

        Args:
            components: The unweighted components.

        Returns:
            The loss result with the unweighted components.

        Example:
            >>> a = torch.tensor(0.5, requires_grad=True)
            >>> b = torch.tensor(0.1, requires_grad=True)
            >>> lr = ComputableResultBase.from_components_unweighted({"a": a, "b": b})
            >>> lr
            ComputableResultBase(
                total_unweighted: tensor(0.6000, requires_grad=True)
                total: tensor(0.6000, requires_grad=True)
                components_unweighted: {'a': tensor(0.5000, requires_grad=True), 'b': tensor(0.1000, requires_grad=True)}
                components: {'a': tensor(0.5000, requires_grad=True), 'b': tensor(0.1000, requires_grad=True)}
            )
        """
        total = sum(components.values(), start=next(iter(components.values())).new_zeros(()))
        return cls.from_unweighted(total, components)

    @classmethod
    def from_components(cls, components: dict[str, torch.Tensor]) -> Self:
        """Alias for from_components_unweighted.

        Args:
            components: The unweighted components.

        Returns:
            The loss result with the unweighted components.
        """
        return cls.from_components_unweighted(components)

    # ---------- transforms ----------
    def scaled(self, factor: float, component_name: str | None = None) -> Self:
        """Return a new ComputableResultBase with the total and components scaled by the factor.

        If component_name is provided, only the component with that name is scaled.

        Args:
            factor: The factor to scale the total and components by.
            component_name: The name of the component to scale. If not provided, the total and all components
                are scaled. Default is :obj:`None`.

        Returns:
            The scaled ComputableResultBase object.

        Examples:
            Example 1:
                >>> a = torch.tensor(0.5, requires_grad=True)
                >>> b = torch.tensor(0.1, requires_grad=True)
                >>> lr = ComputableResultBase.from_components_unweighted({"a": a, "b": b})
                >>> lr.scaled(3.0, "a")
                ComputableResultBase(
                    total_unweighted: tensor(0.6000, requires_grad=True)
                    total: tensor(1.6000, requires_grad=True)
                    components_unweighted: {'a': tensor(0.5000, requires_grad=True), 'b': tensor(0.1000, requires_grad=True)}
                    components: {'a': tensor(1.5000, grad_fn=<MulBackward0>), 'b': tensor(0.1000, requires_grad=True)}
                )

            Example 2:
                >>> a = torch.tensor(0.5, requires_grad=True)
                >>> b = torch.tensor(0.1, requires_grad=True)
                >>> lr = ComputableResultBase.from_components_unweighted({"a": a, "b": b})
                >>> lr.scaled(3.0)
                ComputableResultBase(
                    total_unweighted: tensor(0.6000, requires_grad=True)
                    total: tensor(1.8000, requires_grad=True)
                    components_unweighted: {'a': tensor(0.5000, requires_grad=True), 'b': tensor(0.1000, requires_grad=True)}
                    components: {'a': tensor(1.5000, grad_fn=<MulBackward0>), 'b': tensor(0.3000, grad_fn=<MulBackward0>)}
                )
        """
        if factor == 1.0:
            return self
        if component_name:
            if component_name not in self.components_unweighted:
                raise ValueError(f"Component {component_name} not found in components_unweighted")
            components = self.components.copy()
            components[component_name] = components[component_name] * factor
            comp_values = list(components.values())
            return type(self)(
                total_unweighted=self.total_unweighted,
                total=sum(comp_values[1:], start=comp_values[0]),
                components_unweighted=self.components_unweighted.copy(),
                components=components,
            )
        return type(self)(
            total_unweighted=self.total_unweighted,
            total=self.total_unweighted * factor,
            components_unweighted=self.components_unweighted.copy(),
            components={k: v * factor for k, v in self.components_unweighted.items()},
        )

    def prefixed(self, prefix: str | None = None) -> Self:
        """Prefix component names (both weighted and unweighted).

        Args:
            prefix: The prefix to add to the component names. If None, do nothing. Default is :obj:`None`.

        Returns:
            The prefixed ComputableResultBase object.

        Examples:
            >>> a = torch.tensor(0.5, requires_grad=True)
            >>> b = torch.tensor(0.1, requires_grad=True)
            >>> lr = ComputableResultBase.from_components_unweighted({"a": a, "b": b})
            >>> print(lr)
            >>> print(lr.prefixed("loss"))
            ComputableResultBase(
                total_unweighted: tensor(0.6000, requires_grad=True)
                total: tensor(0.6000, requires_grad=True)
                components_unweighted: {'a': tensor(0.5000, requires_grad=True), 'b': tensor(0.1000, requires_grad=True)}
                components: {'a': tensor(0.5000, requires_grad=True), 'b': tensor(0.1000, requires_grad=True)}
            )
            ComputableResultBase(
                total_unweighted: tensor(0.6000, requires_grad=True)
                total: tensor(0.6000, requires_grad=True)
                components_unweighted: {'loss/a': tensor(0.5000, requires_grad=True), 'loss/b': tensor(0.1000, requires_grad=True)}
                components: {'loss/a': tensor(0.5000, requires_grad=True), 'loss/b': tensor(0.1000, requires_grad=True)}
            )
        """
        if not prefix:
            return self
        cu = {f"{prefix}/{k}": v for k, v in self.components_unweighted.items()}
        cw = {f"{prefix}/{k}": v for k, v in self.components.items()}
        return type(self)(
            total_unweighted=self.total_unweighted,
            total=self.total,
            components_unweighted=cu,
            components=cw,
        )

    # ---------- composition and other operations ----------
    def __add__(self, other: float | int | Self) -> Self:
        """Add two :class:`ComputableResultBase` objects (sum totals; merge components; sum on key collisions) or a scalar.

        Args:
            other (float | int | ComputableResultBase): The other :class:`ComputableResultBase` to add or a scalar to add.

        Returns:
            The sum of the two :class:`ComputableResultBase` objects.

        Examples:
            >>> a = torch.tensor(0.5, requires_grad=True)
            >>> b = torch.tensor(0.1, requires_grad=True)
            >>> lr1 = ComputableResultBase.from_components_unweighted({"a": a, "b": b})
            >>> lr2 = ComputableResultBase.from_components_unweighted({"a": a, "b": b})
            >>> lr = lr1 + lr2
            >>> lr
            ComputableResultBase(
                total_unweighted: tensor(1.2000, requires_grad=True)
                total: tensor(1.2000, requires_grad=True)
                components_unweighted: {'a': tensor(0.5000, requires_grad=True), 'b': tensor(0.1000, requires_grad=True)}
                components: {'a': tensor(0.5000, requires_grad=True), 'b': tensor(0.1000, requires_grad=True)}
            )
        """
        if isinstance(other, type(self)):
            # unweighted
            it_u = iter([self.total_unweighted, other.total_unweighted])
            total_u = next(it_u)
            for v in it_u:
                total_u = total_u + v
            cu = dict(self.components_unweighted)
            for k, v in other.components_unweighted.items():
                cu[k] = (cu[k] + v) if k in cu else v
            # weighted
            it_w = iter([self.total, other.total])
            total_w = next(it_w)
            for v in it_w:
                total_w = total_w + v
            cw = dict(self.components)
            for k, v in other.components.items():
                cw[k] = (cw[k] + v) if k in cw else v
            return type(self)(total_unweighted=total_u, total=total_w, components_unweighted=cu, components=cw)

        if isinstance(other, (int, float)):
            scalar = other
            return type(self)(
                total_unweighted=self.total_unweighted + scalar,
                total=self.total + scalar,
                components_unweighted={k: v + scalar for k, v in self.components_unweighted.items()},
                components={k: v + scalar for k, v in self.components.items()},
            )

        raise NotImplementedError(f"Cannot add {type(self)} and {type(other)}")

    def __radd__(self, scalar: float | int) -> Self:
        """Add the :class:`ComputableResultBase` to a scalar (add totals; add components).

        Args:
            scalar: The scalar to add to the :class:`ComputableResultBase`.

        Returns:
            The scalar added to the :class:`ComputableResultBase`.

        Note:
            This is the same as :meth:`__add__`.
        """
        return self + scalar

    def __neg__(self) -> Self:
        """Negate the :class:`ComputableResultBase` (negate totals; negate components).

        Returns:
            The :class:`ComputableResultBase` negated.
        """
        return type(self)(
            total_unweighted=-self.total_unweighted,
            total=-self.total,
            components_unweighted={k: -v for k, v in self.components_unweighted.items()},
            components={k: -v for k, v in self.components.items()},
        )

    def __sub__(self, other: float | int | Self) -> Self:
        """Subtract two :class:`ComputableResultBase` objects (subtract totals; merge components; subtract on key collisions)
        or a scalar.

        Args:
            other (:obj:`float` | :obj:`int` | :class:`ComputableResultBase`): The other :class:`ComputableResultBase` to subtract or a
                scalar to subtract.
        """
        if isinstance(other, type(self)):
            return self + other.__neg__()
        scalar = other
        return self + (-scalar)

    def __rsub__(self, scalar: float | int) -> Self:
        """Subtract the :class:`ComputableResultBase` from a scalar (subtract totals; subtract components).

        Args:
            scalar: The scalar to subtract from the :class:`ComputableResultBase`.
        """
        return self.__neg__() + scalar

    def __mul__(self, other: float | int | Self) -> Self:
        """Multiply the :class:`ComputableResultBase` by a scalar or another :class:`ComputableResultBase`.

        If other is a :class:`ComputableResultBase`, this expects the other :class:`ComputableResultBase` to have the same components
        and will multiply the components of the :class:`ComputableResultBase` by the components of the other :class:`ComputableResultBase`,
        then get the sum of the components.

        If other is a scalar, this will multiply the total and components of the :class:`ComputableResultBase` by the scalar.

        Args:
            other (:obj:`float` | :obj:`int` | :class:`ComputableResultBase`): The scalar or other :class:`ComputableResultBase`
            to multiply by.
        """
        if isinstance(other, type(self)):
            cu = {k: v * other.components_unweighted[k] for k, v in self.components_unweighted.items()}
            cw = {k: v * other.components[k] for k, v in self.components.items()}
            cu_values = list(cu.values())
            cw_values = list(cw.values())
            return type(self)(
                total_unweighted=sum(cu_values[1:], start=cu_values[0]) if cu_values else self.total_unweighted * 0,
                total=sum(cw_values[1:], start=cw_values[0]) if cw_values else self.total * 0,
                components_unweighted=cu,
                components=cw,
            )

        if isinstance(other, (int, float)):
            scalar = other
            return type(self)(
                total_unweighted=self.total_unweighted * scalar,
                total=self.total * scalar,
                components_unweighted={k: v * scalar for k, v in self.components_unweighted.items()},
                components={k: v * scalar for k, v in self.components.items()},
            )

        raise NotImplementedError(f"Cannot multiply {type(self)} by {type(other)}")

    def __rmul__(self, scalar: float | int) -> Self:
        """Multiply a scalar by the :class:`ComputableResultBase`.

        Args:
            scalar: The scalar to multiply by the :class:`ComputableResultBase`.

        Returns:
            The scalar multiplied by the :class:`ComputableResultBase`.

        Note:
            This is the same as :meth:`__mul__`.
        """
        return self * scalar

    def __pow__(self, scalar: float | int) -> Self:
        """Raise the :class:`ComputableResultBase` to a power (raise components then get the sum of the components).

        Args:
            scalar: The power to raise the :class:`ComputableResultBase` to.

        Returns:
            The :class:`ComputableResultBase` raised to the power.
        """
        if isinstance(scalar, int) and scalar > 0:
            result = self
            for _ in range(scalar - 1):
                result = result * self
            return result

        cu = {k: v**scalar for k, v in self.components_unweighted.items()}
        cw = {k: v**scalar for k, v in self.components.items()}
        cu_values = list(cu.values())
        cw_values = list(cw.values())
        return type(self)(
            total_unweighted=sum(cu_values[1:], start=cu_values[0]) if cu_values else self.total_unweighted**scalar,
            total=sum(cw_values[1:], start=cw_values[0]) if cw_values else self.total**scalar,
            components_unweighted=cu,
            components=cw,
        )

    def __abs__(self) -> Self:
        """Absolute value of the :class:`ComputableResultBase` (absolute values of components then get the sum of the components).

        Returns:
            The :class:`ComputableResultBase` with absolute values.
        """
        cu = {k: abs(v) for k, v in self.components_unweighted.items()}
        cw = {k: abs(v) for k, v in self.components.items()}
        cu_values = list(cu.values())
        cw_values = list(cw.values())
        return type(self)(
            total_unweighted=sum(cu_values[1:], start=cu_values[0]) if cu_values else abs(self.total_unweighted),
            total=sum(cw_values[1:], start=cw_values[0]) if cw_values else abs(self.total),
            components_unweighted=cu,
            components=cw,
        )

    def __truediv__(self, other: float | int | Self) -> Self:
        """Divide the :class:`ComputableResultBase` by a scalar or another :class:`ComputableResultBase`.

        If other is a :class:`ComputableResultBase`, this expects the other :class:`ComputableResultBase`
        to have the same components and will divide the components of the :class:`ComputableResultBase`
        by the components of the other :class:`ComputableResultBase`, then get the sum of the components.

        If other is a scalar, this will divide the total and components of the :class:`ComputableResultBase`
        by the scalar.

        Args:
            other: The scalar or other :class:`ComputableResultBase` to divide
                by. If other is a :class:`ComputableResultBase`, this expects the other :class:`ComputableResultBase`
                to have the same components.

        Returns:
            The :class:`ComputableResultBase` divided by the scalar or other :class:`ComputableResultBase`.
        """
        if isinstance(other, type(self)):
            cu = {k: v / other.components_unweighted[k] for k, v in self.components_unweighted.items()}
            cw = {k: v / other.components[k] for k, v in self.components.items()}
            cu_values = list(cu.values())
            cw_values = list(cw.values())
            return type(self)(
                total_unweighted=sum(cu_values[1:], start=cu_values[0]) if cu_values else self.total_unweighted / 1,
                total=sum(cw_values[1:], start=cw_values[0]) if cw_values else self.total / 1,
                components_unweighted=cu,
                components=cw,
            )

        if isinstance(other, (int, float)):
            scalar = other
            return type(self)(
                total_unweighted=self.total_unweighted / scalar,
                total=self.total / scalar,
                components_unweighted={k: v / scalar for k, v in self.components_unweighted.items()},
                components={k: v / scalar for k, v in self.components.items()},
            )

        raise NotImplementedError(f"Cannot divide {type(self)} by {type(other)}")

    def __rtruediv__(self, scalar: float | int) -> Self:
        """Divide a scalar by the :class:`ComputableResultBase`.

        Args:
            scalar: The scalar to divide by.

        Returns:
            The :class:`ComputableResultBase` divided by the scalar.
        """
        return self**-1 * scalar

    # ---------- logging ----------

    def to_log(*args: Any, **kwargs: Any) -> dict[str, float]:
        raise NotImplementedError("Subclasses must implement to_log()")

    def to_log_str(self, num_decimals: int = 4, prefix: str = "", include_unweighted: bool = False) -> str:
        """Return a string of the :class:`ComputableResultBase` losses ready for logging.

        Args:
            num_decimals: The number of decimals to round the metrics to. Default is ``4``.
            prefix: The prefix to add to the component names. Default is ``""``.
            include_unweighted: If True, also return unweighted metrics. Default is ``False``.

        Returns:
            The string of the :class:`ComputableResultBase` losses ready for logging.
        """
        to_log_dict = self.to_log(prefix, include_unweighted)
        return ", ".join([f"{k}: {v:.{num_decimals}f}" for k, v in to_log_dict.items()])

    def __str__(self) -> str:
        """String representation of :class:`ComputableResultBase`.

        Returns:
            The string representation of the ComputableResultBase.
        """
        str_msg = f"{type(self).__name__}(\n"
        str_msg += f"  total_unweighted: {str(self.total_unweighted)}\n"
        str_msg += f"  total: {str(self.total)}\n"
        str_msg += f"  components_unweighted: {str(self.components_unweighted)}\n"
        str_msg += f"  components: {str(self.components)}\n"
        str_msg += ")"
        return str_msg

    def __repr__(self) -> str:
        """Return a string representation of :class:`ComputableResultBase`.

        This is the same as :meth:`__str__`.

        Returns:
            The string representation of the ComputableResultBase.
        """
        return str(self)

    def to(self, *args: Any, **kwargs: Any) -> Self:
        """Move the :class:`ComputableResultBase` to a device.

        Args:
            *args: Positional arguments.
            **kwargs: Keyword arguments.
        """
        self.total_unweighted = self.total_unweighted.to(*args, **kwargs)
        self.total = self.total.to(*args, **kwargs)
        for k, v in self.components_unweighted.items():
            self.components_unweighted[k] = v.to(*args, **kwargs)
        for k, v in self.components.items():
            self.components[k] = v.to(*args, **kwargs)
        return self


class CTFMComputable(nn.Module):
    """Base class for computable objects (losses and metrics).

    This class provides common functionality for objects that:
    - Compute a result from inputs
    - Apply a multiplier to scale the result
    - Support argument binding for flexible input mapping
    - Have a display name for logging

    Subclasses should override :meth:`_get_default_display_name` to customize the default name.
    The default name is the class name.

    Subclasses should implement :meth:`compute` to compute the result.
    The result should be a :class:`ComputableResultBase` object.

    Subclasses should implement :meth:`forward` to forward the result.
    The result should be a :class:`ComputableResultBase` object.

    Args:
        multiplier: The scalar multiplier to apply to the computed result. Default is ``1.0``.
        arg_bindings: Argument bindings to map compute parameters to context keys.
            This is useful to be used by third party functions
            to bind the arguments to the compute method. For example, if `arg_bindings` is
            `{"input": "inp1", "target": "tar1"}`, then the compute method will be called as:
            `compute(inp1, tar1)` instead of `compute(input, target)`. Default is :obj:`None`.
        display_name: Custom name for this instance used in logging and display. Default is :obj:`None`.
            This is useful to be used by third party functions to display the name of the computable object.
            If :obj:`None`, the default display name will be used.
            The default display name is the class name. Default is :obj:`None`.
    """

    def __init__(
        self,
        multiplier: float = 1.0,
        arg_bindings: dict[str, str] | None = None,
        display_name: str | None = None,
    ) -> None:
        """Initialize CTFMComputable.

        Args:
            multiplier: The scalar multiplier to apply after compute(). Default is 1.0.
            arg_bindings: Argument bindings for the compute method.
            display_name: Custom name for logging. If None, uses class name.
        """
        super().__init__()
        self.multiplier = multiplier

        arg_bindings = arg_bindings or {}
        self.validate_arg_bindings(arg_bindings)
        self.arg_bindings = arg_bindings

        # Subclasses should override this logic to customize the default name
        self.display_name = display_name if display_name else self._get_default_display_name()

    def _get_default_display_name(self) -> str:
        """Get the default display name by stripping common suffixes.

        Subclasses can override this to customize default naming.
        """
        return self.__class__.__name__.lower()

    def validate_arg_bindings(self, arg_bindings: dict[str, str]) -> None:
        """Validate that arg_bindings reference actual compute() parameters.

        Args:
            arg_bindings: The argument bindings to validate.

        Raises:
            ValueError: If any binding key is not a parameter of compute().
        """
        if not arg_bindings:
            return

        # Use inspect.signature for robust parameter inspection
        sig = inspect.signature(self.compute)
        valid_params = set(sig.parameters.keys())

        for k in arg_bindings.keys():
            if k not in valid_params:
                raise ValueError(
                    f"Argument {k} in arg_bindings not found in "
                    f"{self.__class__.__name__}.compute() parameters: {valid_params}"
                )

    def compute(self, *args: Any, **kwargs: Any) -> ComputableResultBase:
        """Compute the unweighted result.

        This method must be implemented by subclasses.

        Args:
            *args: Positional arguments.
            **kwargs: Keyword arguments.

        Returns:
            The computed result (a :class:`ComputableResultBase` object).

        Raises:
            NotImplementedError: If subclass doesn't implement this.
        """
        raise NotImplementedError("Subclasses must implement compute()")

    def forward(self, *args: Any, **kwargs: Any) -> ComputableResultBase:
        r"""Forward pass of :class:`CTFMComputable`.

        This method calls :meth:`compute` and scales the result by the :attr:`multiplier`.

        Args:
            \*args: The arguments to pass to the :meth:`compute` method.
            \*\*kwargs: The keyword arguments to pass to the :meth:`compute` method.

        Returns:
            The weighted loss result.
        """
        result = self.compute(*args, **kwargs)  # unweighted
        if not isinstance(result, ComputableResultBase):
            raise TypeError(f"`compute` must return ComputableResultBase, got {type(result)}")

        if self.multiplier == 1.0:
            return result

        return result.scaled(self.multiplier)

    def __str__(self) -> str:
        """String representation of :class:`CTFMComputable`.

        Returns:
            The string representation of :class:`CTFMComputable`.
        """
        kwargs = own_init_params(self.__class__)

        str_msg = f"{self.__class__.__name__}(\n"
        str_msg += f"  multiplier={self.multiplier},\n"
        if self.arg_bindings:
            str_msg += f"  arg_bindings={self.arg_bindings},\n"
        str_msg += f"  display_name={self.display_name},\n"
        str_msg += f"  kwargs={kwargs}\n"
        str_msg += ")"
        return str_msg

    def __repr__(self) -> str:
        """String representation of :class:`CTFMComputable`.

        Returns:
            The string representation of :class:`CTFMComputable`.
        """
        return self.__str__()
