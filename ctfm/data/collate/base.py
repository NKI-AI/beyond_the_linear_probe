"""Base class for collate functions for the CTFM framework."""

import logging
from abc import ABC
from typing import Any

import torch
from torch.utils.data import default_collate as torch_default_collate

from ctfm.data.policies import FollowSpec, KeySpec
from ctfm.utils import warn_once

logger = logging.getLogger(__name__)


class CollateFn(ABC):
    """Base class for collate functions for the CTFM framework.

    It uses :func:`torch.utils.data.default_collate` to collate the batch. For more complex batching,
    derive from this class and override the :meth:`__call__` method.

    Args:
        key_specs: The key specs containing the ``dtype`` and ``add_channel_dim`` flags. Default is :obj:`None`.
        follows: The follows specs containing of keys that inherit spec from another key. Default is :obj:`None`.
        default_spec: Default spec to use for keys not explicitly defined in key_specs. Default is :obj:`None`.
    """

    def __init__(
        self,
        key_specs: dict[str, KeySpec] | None = None,
        follows: dict[str, FollowSpec] | None = None,
        default_spec: KeySpec | None = None,
    ) -> None:
        """Inits :class:`CollateFn`.

        Args:
            key_specs: The key specs containing the ``dtype`` and ``add_channel_dim`` flags. Default is :obj:`None`.
            follows: The follows specs containing of keys that inherit spec from another key. Default is :obj:`None`.
            default_spec: Default spec to use for keys not explicitly defined in key_specs. Default is :obj:`None`.
        """
        self.key_specs = key_specs or {}
        self.follows = follows or {}
        self.default_spec = default_spec or KeySpec(add_channel_dim=False, dtype=None, contiguous=True)

    def __call__(self, batch: list[Any]) -> Any:
        """Collates the batch.

        Args:
            batch: The batch to collate.

        Returns:
            The collated batch.
        """
        out = torch_default_collate(batch)

        if isinstance(out, dict):
            for key, value in out.items():
                if isinstance(value, torch.Tensor):
                    # Get spec for this key, use default if not found
                    if key in self.follows:
                        spec = self.key_specs.get(self.follows.get(key).follow, self.default_spec)
                    else:
                        spec = self.key_specs.get(key, self.default_spec)
                    # Apply spec transformations
                    if spec.add_channel_dim:
                        value = value.unsqueeze(1)
                    if spec.dtype:
                        value = value.to(getattr(torch, spec.dtype))
                    if spec.contiguous:
                        value = value.contiguous()
                    out[key] = value
        else:
            if len(self.key_specs) > 0:
                warn_once("CollateFn output is not a dict and key specs are provided. Ignoring key specs.")

        return out
