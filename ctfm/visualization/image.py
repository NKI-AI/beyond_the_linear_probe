"""Image visualization for CTFM framework."""

import torch
from typing_extensions import override

from ctfm.visualization.base import BaseVisualizer

__all__ = ["ImageVisualizer"]


class ImageVisualizer(BaseVisualizer):
    """Visualizer for single images.

    Args:
        arg_bindings: The argument bindings to use for the visualizer. Default is :obj:`None`.
        display_name: The display name of the visualizer. Default is :obj:`None`.
        only_once: If :obj:`True`, visualize each unique sample only once. Default is :obj:`False`.
        num_samples: The maximum number of samples to visualize. Default is :obj:`1`.
    """

    def __init__(
        self,
        arg_bindings: dict[str, str] | None = None,
        display_name: str | None = None,
        only_once: bool = False,
        num_samples: int = 1,
    ) -> None:
        """Inits :class:`ImageVisualizer`.

        Args:
            arg_bindings: The argument bindings to use for the visualizer. Default is :obj:`None`.
            display_name: The display name of the visualizer. Default is :obj:`None`.
            only_once: If :obj:`True`, visualize each unique sample only once. Default is :obj:`False`.
            num_samples: The maximum number of samples to visualize. Default is :obj:`1`.
        """
        super().__init__(
            arg_bindings=arg_bindings, only_once=only_once, num_samples=num_samples, display_name=display_name
        )
        # self._display_name = display_name or "image"

        if not self._arg_bindings:
            self.arg_bindings = {"image": "data"}

    @override
    def _get_default_display_name(self) -> str:
        """Get the default display name of the visualizer.

        Returns:
            The default display name of the visualizer.
        """
        return "image"

    def render_visualization(self, image: torch.Tensor) -> torch.Tensor:
        """Render the image.

        Args:
            image: The image to render. Must be in :math:`(B, C, H, W)` or :math:`(C, H, W)` format.

        Returns:
            The rendered image. Must be in :math:`(B, C, H, W)` format.
        """
        if image.dim() == 4:
            return image  # already batched
        if image.dim() == 3:
            return image.unsqueeze(0)  # (1, C, H, W)
        raise ValueError(f"Expected image of shape (B,C,H,W) or (C,H,W), got {tuple(image.shape)}")
