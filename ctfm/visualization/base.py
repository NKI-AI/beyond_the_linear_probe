"""Base classes for visualization in CTFM framework."""

import logging
from abc import ABC, abstractmethod
from typing import Any

import torch

__all__ = ["BaseVisualizer"]


class BaseVisualizer(ABC):
    """Base class for all visualizers in CTFM framework.

    Subclasses implement `render_visualization(...)` with explicit typed args.
    `arg_bindings` maps those arg names to context keys.

    The framework still calls `visualize(contexts)`, but the binding is handled here.
    """

    def __init__(
        self,
        arg_bindings: dict[str, str] | None = None,
        only_once: bool = False,
        num_samples: int = 1,
        display_name: str | None = None,
    ) -> None:
        """Inits :class:`BaseVisualizer`.

        Args:
            arg_bindings: The argument bindings to use for the visualizer. Default is :obj:`None`.
            only_once: If :obj:`True`, visualize each unique sample only once. Default is :obj:`False`.
            num_samples: The maximum number of samples to visualize. Default is :obj:`1`.
            display_name: The display name of the visualizer. Default is :obj:`None`.
        """

        self._arg_bindings = arg_bindings or {}
        self._only_once = only_once
        self._num_samples = num_samples

        self._display_name = display_name

        self.logger = logging.getLogger(__name__)

    @abstractmethod
    def render_visualization(self, *args: Any, **kwargs: Any) -> Any:
        """Render visualization from already-bound arguments.

        Subclasses should define a concrete signature, e.g.
            ``def render_visualization(self, *args, **kwargs) -> Any: return ...``

        Args:
            *args: The arguments to render the visualization from.
            **kwargs: The keyword arguments to render the visualization from.

        Returns:
            A visualization. If returning a torch.Tensor, prefer :math:`(B, ...)` or :math:`(...)`.
        """
        raise NotImplementedError("Subclasses must implement `render_visualization`.")

    def visualize(self, contexts: list[dict[str, Any]]) -> dict[str, Any]:
        """Visualize the provided contexts.

        This is the framework-facing method. It binds args and delegates to :meth:`render_visualization`.

        Args:
            contexts: The contexts to visualize.

        Returns:
            A dictionary of visualizations. The key is the display name of the visualizer and the value is
                the visualization.
        """
        visuals: list[Any] = []
        processed = 0

        for context in contexts:
            if processed >= self.num_samples:
                break

            try:
                bound_args = self.bind_args(context)
                visual = self.render_visualization(**bound_args)

                if visual is None:
                    continue

                # If visual is a tensor, enforce a batch dimension so we can concatenate.
                if isinstance(visual, torch.Tensor):
                    if visual.dim() == 0:
                        visual = visual.unsqueeze(0)
                    elif visual.dim() >= 1:
                        # If it's not batched (e.g., (C,H,W)), treat as a single sample.
                        # Heuristic: if first dim isn't a "batch" in your convention, you can still return (B,...).
                        # Here we assume that (C,H,W) should become (1,C,H,W).
                        if visual.dim() == 3:
                            visual = visual.unsqueeze(0)

                    b = visual.shape[0]
                    remaining = self.num_samples - processed
                    if b > remaining:
                        visual = visual[:remaining]
                        b = remaining

                    visuals.append(visual)
                    processed += b
                else:
                    # Non-tensor visuals: treat as "one sample" per context.
                    visuals.append(visual)
                    processed += 1

            except Exception as e:
                self.logger.warning(f"Visualizer {self.__class__.__name__} failed with error: {e}")
                continue

        if not visuals:
            return {}

        # Default aggregation: tensors -> cat, otherwise list.
        if all(isinstance(a, torch.Tensor) for a in visuals):
            try:
                stacked = torch.cat(visuals, dim=0)
                return {self.display_name: stacked}
            except Exception as e:
                self.logger.warning(f"Failed to concat visuals: {e}")
                return {}
        else:
            return {self.display_name: visuals}

    def _get_default_display_name(self) -> str:
        """Get the default display name of the visualizer.

        Returns:
            The default display name of the visualizer.
        """
        return self.__class__.__name__.lower()

    @property
    def display_name(self) -> str:
        """Get the display name of the visualizer.

        Returns:
            The display name of the visualizer.
        """
        return self._display_name or self._get_default_display_name()

    @property
    def name(self) -> str:
        """Get the name of the visualizer.

        Alias for :attr:`display_name`.

        Returns:
            The name of the visualizer.
        """
        return self.display_name

    @property
    def num_samples(self) -> int:
        """Get the number of samples to visualize.

        Returns:
            The number of samples to visualize.
        """
        return self._num_samples

    @property
    def only_once(self) -> bool:
        """Get if the visualizer should visualize each unique sample only once.

        Returns:
            If the visualizer should visualize each unique sample only once.
        """
        return self._only_once

    @property
    def arg_bindings(self) -> dict[str, str]:
        """Get the argument bindings of the visualizer.

        Returns:
            The argument bindings of the visualizer.
        """
        return self._arg_bindings

    @arg_bindings.setter
    def arg_bindings(self, value: dict[str, str]) -> None:
        """Set the argument bindings of the visualizer.

        Args:
            value: The argument bindings to set.
        """
        self._arg_bindings = value

    def bind_args(self, context: dict[str, Any]) -> dict[str, Any]:
        """Bind context keys to parameter names using arg_bindings.

        Args:
            context: The context to bind arguments to.

        Returns:
            A dictionary of bound arguments.
        """
        bound_args: dict[str, Any] = {}
        for param_name, context_key in self.arg_bindings.items():
            if context_key not in context:
                raise KeyError(
                    f"Visualizer {self.__class__.__name__} expected context key '{context_key}' "
                    f"for parameter '{param_name}', but it was not found. "
                    f"Available keys: {list(context.keys())}"
                )
            bound_args[param_name] = context[context_key]
        return bound_args
