"""List collate function for the CTFM framework.

This is useful tasks where the dataloader is on an accelerator, hence collation happens on the CPU.
"""

import logging
from typing import Any

import numpy as np
import torch
from typing_extensions import override

from ctfm.data.collate.base import CollateFn
from ctfm.data.policies import FollowSpec, KeySpec

logger = logging.getLogger(__name__)


class ListCollateFn(CollateFn):
    r"""List collate that **does not** stack or pad.

    Returns a :obj:`dict`\[:obj:`str`, :obj:`list`\[:obj:`~typing.Any`\]\].

    This CPU-only collate performs, per sample and per key:

        - numpy -> torch
        - contiguous tensors
        - optional dtype enforcement (:class:`~ctfm.data.policies.KeySpec.dtype`)
        - optional channel dim (:class:`~ctfm.data.policies.KeySpec.add_channel_dim`)
        - optional pin_memory via wrapper
        - returns :obj:`dict`\[:obj:`str`, :obj:`list`\[:obj:`~typing.Any`\]\] (no stacking/padding)


    Args:
        key_specs: The key specs containing the :attr:`~ctfm.data.policies.KeySpec.dtype`,
            :attr:`~ctfm.data.policies.KeySpec.add_channel_dim` and
            :attr:`~ctfm.data.policies.KeySpec.contiguous` flags. Default is :obj:`None`.
        follows: The follows specs containing of keys that inherit spec from another key. Default is :obj:`None`.
        default_spec: Default spec to use for keys not explicitly defined in ``key_specs``. Default is :obj:`None`.

    Example:
        >>> key_specs = {"a": KeySpec(dtype="float32", add_channel_dim=True)}
        >>> batch = [{"a": [1, 2, 3], "b": [4, 5, 6, 7]}]
        >>> collate_fn = ListCollateFn(key_specs=key_specs)
        >>> collate_fn(batch)
        {"a": [1, 2, 3], "b": [4, 5, 6, 7]}
        >>> batch = [{"a": np.array([1, 2, 3]), "b": np.array([4, 5, 6, 7])}]
        >>> collate_fn(batch)
        {"a": [tensor([1, 2, 3])], "b": [tensor([4, 5, 6, 7])]}
    """

    def __init__(
        self,
        key_specs: dict[str, KeySpec] | None = None,
        follows: dict[str, FollowSpec] | None = None,
        default_spec: KeySpec | None = None,
    ) -> None:
        """Inits :class:`ListCollateFn`.

        Args:
            key_specs: The key specs containing the :attr:`~ctfm.data.policies.KeySpec.dtype`,
                :attr:`~ctfm.data.policies.KeySpec.add_channel_dim`
                and :attr:`~ctfm.data.policies.KeySpec.contiguous` flags. Default is :obj:`None`.
            follows: The follows specs containing of keys that inherit spec from another key. Default is :obj:`None`.
            default_spec: Default spec to use for keys not explicitly defined in ``key_specs``. Default is :obj:`None`.
        """
        super().__init__(key_specs=key_specs, follows=follows, default_spec=default_spec)

    @override
    def __call__(self, batch: list[dict[str, Any]], *, pin_memory: bool = False) -> dict[str, list[Any]]:
        """Calls the list collate function.

        Args:
            batch: The batch to collate.
            pin_memory: Whether to pin the memory of the batch. Default is ``False``.

        Returns:
            The collated batch.
        """
        # Initialize output dictionary
        out: dict[str, list[Any]] = {}
        for sample in batch:
            for k, v in sample.items():
                if isinstance(v, np.ndarray):
                    v = torch.from_numpy(v)
                elif isinstance(v, (list, tuple)):
                    v = torch.tensor(v)
                elif isinstance(v, str):
                    v = v
                elif isinstance(v, int):
                    v = torch.tensor([v], dtype=torch.int64)
                elif isinstance(v, float):
                    v = torch.tensor([v], dtype=torch.float32)
                if torch.is_tensor(v):
                    # Get spec for this key, use default if not found
                    if k in self.follows:
                        spec = self.key_specs.get(self.follows.get(k).follow, self.default_spec)
                    else:
                        spec = self.key_specs.get(k, self.default_spec)
                    if spec and spec.dtype:
                        v = v.to(getattr(torch, spec.dtype))
                    if spec and spec.contiguous:
                        v = v.contiguous()
                    if spec:
                        if spec.add_channel_dim:
                            v = v.unsqueeze(0)
                out.setdefault(k, []).append(v)
        return out
