"""Memory management utilities for PyTorch."""

import gc

import torch

_OOM_PATTERNS = (
    "out of memory",
    "cuda out of memory",
    "mps out of memory",
    "defaultcpuallocator: can't allocate memory",
    "failed to allocate",
    "cannot allocate memory",
)


def is_oom_error(exc: BaseException) -> bool:
    """Heuristically detect out of memory (OOM) errors across CUDA/MPS/CPU backends.

    Args:
        exc: The exception to check for OOM errors.

    Returns:
        `True` if the exception is an OOM error, `False` otherwise.
    """
    s = str(exc).lower()
    return isinstance(exc, MemoryError) or any(p in s for p in _OOM_PATTERNS)


def empty_device_cache(device: torch.device | None) -> None:
    """Best-effort memory release for CUDA/MPS/XPU; GC fallback for CPU/unknown.

    Args:
        device: The device to empty the cache for. If `None`, all devices are emptied.
    """
    try:
        if device is None:
            gc.collect()
            return
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
            # Optionally: torch.cuda.ipc_collect()
        elif device.type == "mps" and hasattr(torch, "mps") and torch.mps.is_available():
            torch.mps.empty_cache()
        elif device.type == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
            torch.xpu.empty_cache()
        else:
            gc.collect()
    except Exception:
        # Never let cleanup crash the caller
        gc.collect()
