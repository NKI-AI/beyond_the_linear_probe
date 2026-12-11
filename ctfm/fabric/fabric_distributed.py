"""Fabric distributed utilities for the CTFM framework."""

from contextlib import AbstractContextManager
from typing import Any, Iterator

import torch
import torch.distributed as dist
import torch.nn as nn
from lightning.fabric import Fabric
from lightning.fabric.wrappers import _FabricModule
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP


def all_gather_object(fabric: Fabric | None, obj: Any) -> list[Any]:
    """Gather a Python object from all ranks if running distributed.

    Uses Fabric to determine whether we're distributed. Uses torch.distributed for the
    actual object gather (Fabric doesn't provide an object gather API).

    Args:
        fabric: Fabric instance. Can be :obj:`None` if not running distributed.
        obj: Any picklable Python object to gather. Must be serializable by :obj:`pickle.dumps`.

    Returns:
        A list of gathered objects (length = world_size). In single-process runs, returns ``[obj]``.
    """
    if fabric is None or getattr(fabric, "world_size", 1) == 1:
        return [obj]

    if not dist.is_available() or not dist.is_initialized():
        return [obj]

    gathered: list[Any] = [None for _ in range(dist.get_world_size())]
    dist.all_gather_object(gathered, obj)
    return gathered


def gather_and_concat_dict_of_tensors(
    fabric: Fabric | None,
    local: dict[str, torch.Tensor],
    dim: int = 0,
    device: torch.device | str | None = "cpu",
) -> dict[str, torch.Tensor]:
    """Gather dictionary of tensors from all ranks and concatenate along `dim`.

    This supports uneven sizes along `dim` across ranks (e.g. rank0 has :math:`(6, C, H, W)`,
    rank1 has :math:`(7, C, H, W)` -> :math:`(13, C, H, W)`).

    Args:
        fabric: Fabric instance. Can be :obj:`None` if not running distributed.
        local: Dictionary of tensors local to this rank.
        dim: Dimension to concatenate on. Default is ``0``.
        device: Move tensors to this device before concatenation. Default is ``"cpu"``.
                Use :obj:`None` to keep original device (only safe if all tensors already match).

    Returns:
        Dictionary with tensors concatenated across ranks.
    """
    gathered = all_gather_object(fabric, local)  # list[dict[str, Tensor]]

    buckets: dict[str, list[torch.Tensor]] = {}
    for d in gathered:
        if d is None:
            continue
        if not isinstance(d, dict):
            raise TypeError(f"Expected dict from all_gather_object, got {type(d)}: {d!r}")

        for k, v in d.items():
            if not torch.is_tensor(v):
                raise TypeError(f"Expected Tensor for key '{k}', got {type(v)}")
            if device is not None:
                v = v.to(device)
            buckets.setdefault(k, []).append(v)

    return {k: torch.cat(vs, dim=dim) for k, vs in buckets.items()}


def unwrap_fabric_module(module: nn.Module) -> tuple[nn.Module, nn.Module | None]:
    """Unwrap a Fabric module to get the original module and FSDP parent if applicable.

    Args:
        module: The module that may be wrapped by Fabric.

    Returns:
        Tuple of (original_module, fsdp_parent_or_none). The fsdp_parent is the FSDP parent that needs
            summon_full_params if the submodule is accessed through _original_module.
    """
    if isinstance(module, _FabricModule):
        forward_module = module._forward_module
        original_module = module._original_module

        if forward_module is not original_module:
            return original_module, forward_module
        return original_module, None
    return module, None


def is_fsdp_module(module: nn.Module) -> bool:
    """Check if a module is wrapped with FSDP.

    Args:
        module: The module to check.

    Returns:
        :obj:`True` if the module is an FSDP instance.
    """

    return isinstance(module, FSDP)


def summon_full_params_context(module: nn.Module, writeback: bool = True) -> AbstractContextManager:
    """Get a context manager that materializes full parameters for FSDP modules.

    For non-FSDP modules, returns a null context manager.

    Args:
        module: The module to summon full parameters for.
        writeback: If True, changes made to parameters within the context are written back
            to the sharded parameters when the context exits. Default is :obj:`True`.

    Returns:
        A context manager for accessing full parameters.
    """

    return FSDP.summon_full_params(module, writeback=writeback, rank0_only=False)


def get_fsdp_flat_params(module: nn.Module) -> Iterator[torch.Tensor]:
    """Yield flat sharded parameters from an FSDP module.

    This accesses the internal FSDP parameter storage directly.
    Works with FSDP modules that have sharded parameters.

    Args:
        module: The FSDP module.

    Yields:
        Flat sharded parameter tensors.
    """
    for fsdp_module in FSDP.fsdp_modules(module):
        if hasattr(fsdp_module, "_flat_param"):
            yield fsdp_module._flat_param
        elif hasattr(fsdp_module, "params"):
            yield from fsdp_module.params
        elif hasattr(fsdp_module, "_handles"):
            for handle in fsdp_module._handles:
                if hasattr(handle, "flat_param"):
                    yield handle.flat_param
