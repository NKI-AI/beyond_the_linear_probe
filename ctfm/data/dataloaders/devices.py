"""Device-specific acceleration features for dataloaders in the CTFM framework.

This module defines an abstraction over device-specific functionality needed for
accelerated data loading. It includes support for CUDA, MPS (Apple Silicon), XPU (Intel),
and CPU devices.

Each accelerator provides methods for stream management, asynchronous copies, and pin-memory support,
but only CUDA and XPU support asynchronous operations.

Note:
    This module is not meant to be used directly. It is used by the :class:`AcceleratedDataLoader` class.
"""

import logging
from abc import ABC, abstractmethod
from typing import Any

import torch

logger = logging.getLogger(__name__)

__all__ = [
    "CPUAccelerator",
    "create_device_accelerator",
    "CUDAAccelerator",
    "DeviceAccelerator",
    "MPSAccelerator",
    "resolve_device",
    "XPUAccelerator",
]


class DeviceAccelerator(ABC):
    """Abstract base class for device-specific acceleration features.

    Subclasses implement device-specific logic for stream creation, asynchronous
    data transfer, and memory pinning support. This abstraction allows the
    dataloader to work uniformly across CUDA, MPS, and CPU backends.

    Args:
        device: The device for which to configure acceleration features.
    """

    def __init__(self, device: torch.device) -> None:
        """
        Args:
            device: The device for which to configure acceleration features.
        """
        self.device = device
        self._setup_device()

    @abstractmethod
    def _setup_device(self) -> None:
        """Setup device-specific features.

        Raises:
            RuntimeError: If the device is not available or not supported.
        """
        pass

    @abstractmethod
    def supports_async(self) -> bool:
        """Check if the device supports asynchronous operations.

        Returns:
            True if the device supports asynchronous operations, False otherwise.
        """
        pass

    @abstractmethod
    def create_stream(self) -> Any:
        """Create a device-specific stream for asynchronous operations.

        Returns:
            A device-specific stream object, or None if not supported.
        """
        pass

    @abstractmethod
    def wait_stream(self, stream: Any) -> None:
        """Synchronize the current stream with the given stream.

        Args:
            stream: The device-specific stream to wait for.
        """
        pass

    @abstractmethod
    def copy_async(self, src: torch.Tensor, dst: torch.Tensor, stream: Any) -> None:
        """Copy tensor data asynchronously between host and device or within device.

        Args:
            src: The source tensor.
            dst: The destination tensor.
            stream: The stream in which to enqueue the copy.
        """
        pass

    @abstractmethod
    def supports_pin_memory(self) -> bool:
        """Check if the device supports pinned memory.

        Returns:
            True if the device supports pinning host memory, False otherwise.
        """
        pass


class CUDAAccelerator(DeviceAccelerator):
    """CUDA-specific acceleration features.

    Args:
        device: The CUDA device for which to configure acceleration features.
    """

    def _setup_device(self) -> None:
        """Validate CUDA availability.

        Raises:
            RuntimeError: If CUDA is not available.
        """
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")

    def supports_async(self) -> bool:
        """CUDA supports asynchronous operations.

        Returns:
            True.
        """
        return True

    def create_stream(self) -> torch.cuda.Stream:
        """Create a CUDA stream for asynchronous operations.

        Returns:
            A new CUDA stream bound to this accelerator's device.
        """
        return torch.cuda.Stream(self.device)

    def wait_stream(self, stream: torch.cuda.Stream) -> None:
        """Wait for the given CUDA stream to complete.

        Args:
            stream: The stream to wait on.
        """
        torch.cuda.current_stream(self.device).wait_stream(stream)

    def copy_async(self, src: torch.Tensor, dst: torch.Tensor, stream: torch.cuda.Stream) -> None:
        """Copy tensor data asynchronously on a CUDA stream.

        Args:
            src: The source tensor.
            dst: The destination tensor.
            stream: The CUDA stream in which to perform the copy.
        """
        with torch.cuda.stream(stream):
            dst.copy_(src, non_blocking=True)

    def supports_pin_memory(self) -> bool:
        """CUDA supports pinned host memory.

        Returns:
            True.
        """
        return True


class MPSAccelerator(DeviceAccelerator):
    """MPS-specific acceleration features.

    Args:
        device: The MPS device for which to configure acceleration features.
    """

    def _setup_device(self) -> None:
        """Validate MPS availability.

        Raises:
            RuntimeError: If MPS is not available.
        """
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS is not available")

    def supports_async(self) -> bool:
        """MPS has limited async support; returns False.

        Returns:
            False.
        """
        return False

    def create_stream(self) -> None:
        """MPS does not support custom streams.

        Returns:
            None.
        """
        return None

    def wait_stream(self, stream: None) -> None:
        """No-op for MPS since custom streams are not supported."""
        pass

    def copy_async(self, src: torch.Tensor, dst: torch.Tensor, stream: None) -> None:
        """Fallback to synchronous copy on MPS.

        Args:
            src: The source tensor.
            dst: The destination tensor.
            stream: Ignored, as MPS does not support streams.
        """
        dst.copy_(src)

    def supports_pin_memory(self) -> bool:
        """MPS does not properly support pin_memory.

        Returns:
            False.
        """
        return False


class XPUAccelerator(DeviceAccelerator):
    """XPU-specific acceleration features.

    Args:
        device: The device for which to configure acceleration features.
    """

    def _setup_device(self) -> None:
        """Validate XPU availability.

        Raises:
            RuntimeError: If XPU is not available.
        """
        if not hasattr(torch, "xpu") or not torch.xpu.is_available():
            raise RuntimeError("XPU is not available")

    def supports_async(self) -> bool:
        """XPU supports asynchronous operations.

        Returns:
            True.
        """
        return True

    def create_stream(self) -> torch.xpu.Stream:
        """Create an XPU stream for asynchronous operations.

        Returns:
            A new XPU stream bound to this accelerator's device.
        """
        return torch.xpu.Stream(self.device)

    def wait_stream(self, stream: torch.xpu.Stream) -> None:
        """Wait for the given XPU stream to complete.

        Args:
            stream: The stream to wait on.
        """
        torch.xpu.current_stream(self.device).wait_stream(stream)

    def copy_async(self, src: torch.Tensor, dst: torch.Tensor, stream: torch.xpu.Stream) -> None:
        """Copy tensor data asynchronously on an XPU stream.

        Args:
            src: The source tensor.
            dst: The destination tensor.
            stream: The XPU stream in which to perform the copy.
        """
        with torch.xpu.stream(stream):
            dst.copy_(src, non_blocking=True)

    def supports_pin_memory(self) -> bool:
        """XPU supports pinned host memory.

        Returns:
            True.
        """
        return True


class CPUAccelerator(DeviceAccelerator):
    """CPU-specific acceleration features.

    Args:
        device: The CPU device for which to configure acceleration features.
    """

    def _setup_device(self) -> None:
        """No-op for CPU device setup."""
        pass

    def supports_async(self) -> bool:
        """CPU does not support asynchronous device streams.

        Returns:
            False.
        """
        return False

    def create_stream(self) -> None:
        """CPU does not support streams.

        Returns:
            None.
        """
        return None

    def wait_stream(self, stream: None) -> None:
        """No-op for CPU since streams are not supported.

        Args:
            stream: The stream to wait on. Default is :obj:`None`.
        """
        pass

    def copy_async(self, src: torch.Tensor, dst: torch.Tensor, stream: None) -> None:
        """Fallback to synchronous copy on CPU.

        Args:
            src: The source tensor.
            dst: The destination tensor.
            stream: Ignored, as CPU does not support streams. Default is :obj:`None`.
        """
        dst.copy_(src)

    def supports_pin_memory(self) -> bool:
        """CPU does not benefit from pinning host memory.

        Returns:
            False.
        """
        return False


def create_device_accelerator(device: torch.device) -> DeviceAccelerator:
    """Factory function to create the appropriate device accelerator.

    Args:
        device: The device for which to create an accelerator.

    Returns:
        A device-specific accelerator instance.

    Note:
        - Supports ``"cuda"``, ``"mps"``, ``"xpu"`` and ``"cpu"`` device types.
        - Falls back to CPU accelerator if device type is unknown.
    """
    device_type = device.type

    if device_type == "cuda":
        return CUDAAccelerator(device)
    elif device_type == "mps":
        return MPSAccelerator(device)
    elif device_type == "xpu":
        return XPUAccelerator(device)
    elif device_type == "cpu":
        return CPUAccelerator(device)
    else:
        logger.warning(f"Unknown device type: {device_type}. Falling back to CPU.")
        return CPUAccelerator(device)


def resolve_device(device: torch.device | None = None) -> torch.device:
    """Resolve a device from a given device or pick the best available device.

    Args:
        device: If provided, use this device. Otherwise, pick the best available device. Default is :obj:`None`.

    Returns:
        The resolved device. If no device is available, return ``torch.device("cpu")``.
    """
    if device is not None:
        return device
    if torch.cuda.is_available():
        return torch.device(f"cuda:{torch.cuda.current_device()}")
    if hasattr(torch, "mps") and torch.mps.is_available():
        return torch.device("mps")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")
