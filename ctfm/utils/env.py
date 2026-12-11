"""Environment utilities for CTFM framework.

This module contains environment variables, cache directory resolution,
and environment information collection utilities.
"""

import importlib.metadata
import logging
import os
import pathlib
import platform
import sys
import tempfile
from collections import namedtuple

import psutil
import torch
import torch.version

logger = logging.getLogger(__name__)


def resolve_cache_dir(root_dir: pathlib.Path) -> pathlib.Path:
    """Resolve the cache directory.

    This is useful for downloading models and other data. This is useful for bazel build.

    Returns:
        cache_dir_path: The cache directory path.
    """
    cache_dir_path = pathlib.Path(os.environ.get("CTFM_CACHE_DIR", str(root_dir)))
    # Check if the directory is writable
    if os.access(str(cache_dir_path), os.W_OK):
        logger.info("Using cache directory: %s", cache_dir_path)
        return cache_dir_path
    if "CTFM_CACHE_DIR" in os.environ:
        env_path = pathlib.Path(os.environ["CTFM_CACHE_DIR"])
        if os.access(str(env_path), os.W_OK):
            logger.info("Using cache directory: %s", env_path)
            return env_path
    try:
        tmpdir = os.environ.get("TMPDIR", tempfile.gettempdir())
        cache_dir = pathlib.Path(tmpdir) / "ctfm_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        if os.access(str(cache_dir), os.W_OK):
            logger.info("Using cache directory: %s", cache_dir)
            return cache_dir
    except Exception as e:
        logger.warning("Failed to create or access cache directory in TMPDIR: %s", e)

    # Fallback to a default tmp directory
    fallback = pathlib.Path(tempfile.gettempdir()) / "ctfm_cache"
    fallback.mkdir(parents=True, exist_ok=True)
    logger.warning("Falling back to cache directory: %s", fallback)
    return fallback


def get_available_devices() -> dict:
    """Get information about available devices for training.

    Returns:
        devices: Dictionary containing device information with keys:

                - ``'cpu'``: bool - CPU availability
                - ``'cuda'``: bool - CUDA availability
                - ``'mps'``: bool - MPS (Mac GPU) availability
                - ``'device_count'``: dict - Count of each device type
                - ``'recommended'``: str - Recommended device for training
    """
    device_count = {
        "cpu": 1,
        "cuda": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "mps": 1 if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else 0,
    }

    devices: dict[str, bool | dict[str, int] | str] = {
        "cpu": True,  # CPU is always available
        "cuda": torch.cuda.is_available(),
        "mps": hasattr(torch.backends, "mps") and torch.backends.mps.is_available(),
        "device_count": device_count,
    }

    # Determine recommended device
    cuda_available = torch.cuda.is_available()
    cuda_count = device_count["cuda"]
    mps_available = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    if cuda_available and cuda_count > 0:
        devices["recommended"] = "cuda"
    elif mps_available:
        devices["recommended"] = "mps"
    else:
        devices["recommended"] = "cpu"

    return devices


def get_device_memory_info(device: str = "auto") -> dict:
    """Get memory information for a specific device.

    Args:
        device: Device to check memory for. Can be ``'cpu'``, ``'cuda'``, ``'mps'``, or ``'auto'``.
            If ``'auto'``, uses the recommended device.

    Returns:
        memory_info: Dictionary containing memory information.
    """
    if device == "auto":
        devices = get_available_devices()
        device = devices["recommended"]

    memory_info = {"device": device, "total": None, "available": None, "used": None, "percentage": None}

    try:
        if device == "cpu":

            memory = psutil.virtual_memory()
            memory_info.update(
                {
                    "total": memory.total,
                    "available": memory.available,
                    "used": memory.used,
                    "percentage": memory.percent,
                }
            )
        elif device == "cuda" and torch.cuda.is_available():
            memory_info.update(
                {
                    "total": torch.cuda.get_device_properties(0).total_memory,
                    "available": torch.cuda.memory_reserved(0) - torch.cuda.memory_allocated(0),
                    "used": torch.cuda.memory_allocated(0),
                    "percentage": (torch.cuda.memory_allocated(0) / torch.cuda.get_device_properties(0).total_memory)
                    * 100,
                }
            )
        elif device == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            # MPS doesn't provide detailed memory info like CUDA
            memory_info.update({"total": None, "available": None, "used": None, "percentage": None})
    except Exception as e:
        logger.warning(f"Could not get memory info for device {device}: {e}")

    return memory_info


def format_memory_size(bytes_value: int | None) -> str:
    """Format memory size in human readable format.

    Args:
        bytes_value: Memory size in bytes

    Returns:
        formatted: Formatted memory size (e.g., "1.5 GB")
    """
    if bytes_value is None:
        return "Unknown"

    value = float(bytes_value)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if value < 1024.0:
            return f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{value:.1f} PB"


def collect_env_info() -> str:
    """Collects environment information.

    Returns:
        env_info: Environment information as a formatted string.
            Contains the following fields:

                - ``'torch_version'``: PyTorch version
                - ``'lightning_version'``: Lightning version
                - ``'lightning_fabric_version'``: Lightning Fabric version
                - ``'is_debug_build'``: Whether the PyTorch build is a debug build
                - ``'cuda_compiled_version'``: CUDA version used to compile PyTorch
                - ``'python_version'``: Python version
                - ``'python_platform'``: Python platform
                - ``'os'``: OS
                - ``'libc_version'``: Libc version
                - ``'is_cuda_available'``: Whether CUDA is available
                - ``'cuda_runtime_version'``: CUDA runtime version
                - ``'cudnn_version'``: cuDNN version
                - ``'is_mps_available'``: Whether MPS is available
                - ``'mps_device_count'``: Number of MPS devices
                - ``'device_info'``: Device information
                - ``'cpu_info'``: CPU information
                - ``'memory_info'``: Memory information
                - ``'pip_packages'``: Relevant pip packages
    """
    SystemEnv = namedtuple(
        "SystemEnv",
        [
            "torch_version",
            "lightning_version",
            "lightning_fabric_version",
            "is_debug_build",
            "cuda_compiled_version",
            "python_version",
            "python_platform",
            "os",
            "libc_version",
            "is_cuda_available",
            "cuda_runtime_version",
            "cudnn_version",
            "is_mps_available",
            "mps_device_count",
            "device_info",
            "pip_packages",
            "cpu_info",
            "memory_info",
        ],
    )

    def safe_version(pkg: str) -> str:
        try:
            return importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            return "Not installed"

    def get_cudnn_version() -> str:
        try:
            return str(torch.backends.cudnn.version()) if torch.backends.cudnn.is_available() else "Unavailable"
        except Exception:
            return "Unknown"

    def get_cpu_info() -> str:
        try:
            return platform.processor() or platform.machine()
        except Exception:
            return "Unknown"

    def get_device_info() -> str:
        """Get comprehensive device information.

        Returns:
            Device information as a formatted string.
        """
        device_info = []

        # CPU info
        device_info.append(f"CPU: {platform.machine()} ({platform.processor() or 'Unknown'})")

        # CUDA info
        if torch.cuda.is_available():
            device_count = torch.cuda.device_count()
            device_info.append(f"CUDA: {device_count} device(s) available")
            for i in range(device_count):
                device_name = torch.cuda.get_device_name(i)
                device_memory = torch.cuda.get_device_properties(i).total_memory / (1024**3)  # GB
                device_info.append(f"  Device {i}: {device_name} ({device_memory:.1f} GB)")
        else:
            device_info.append("CUDA: Not available")

        # MPS (Mac GPU) info
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device_info.append("MPS: Available (Mac GPU)")
        else:
            device_info.append("MPS: Not available")

        return " | ".join(device_info)

    def get_memory_info() -> str:
        """Get memory information.

        Returns:
            Memory information as a formatted string.
        """
        try:
            import psutil

            memory = psutil.virtual_memory()
            return f"Total: {memory.total / (1024**3):.1f} GB, Available: {memory.available / (1024**3):.1f} GB"
        except ImportError:
            return "psutil not available"
        except Exception:
            return "Unknown"

    # Extended list of relevant packages for Lightning
    pip_packages = {
        pkg: safe_version(pkg)
        for pkg in [
            "torch",
            "lightning",
            "lightning-fabric",
            "numpy",
            "pydantic",
            "omegaconf",
            "torchvision",
            "tensorboard",
            "wandb",
            "flake8",
            "mlflow",
            "psutil",
        ]
    }
    pip_str = "\n    - " + "\n    - ".join(f"{pkg}=={ver}" for pkg, ver in pip_packages.items())

    def pretty_print(env: SystemEnv) -> str:
        lines = [
            f"PyTorch version: {env.torch_version}",
            f"Lightning version: {env.lightning_version}",
            f"Lightning Fabric version: {env.lightning_fabric_version}",
            f"Is debug build: {env.is_debug_build}",
            f"CUDA used to build PyTorch: {env.cuda_compiled_version}",
            f"Python version: {env.python_version}",
            f"Python platform: {env.python_platform}",
            f"OS: {env.os}",
            f"Libc version: {env.libc_version}",
            f"Is CUDA available: {env.is_cuda_available}",
            f"CUDA runtime version: {env.cuda_runtime_version}",
            f"cuDNN version: {env.cudnn_version}",
            f"Is MPS available: {env.is_mps_available}",
            f"MPS device count: {env.mps_device_count}",
            f"Device info summary: {env.device_info}",
            f"CPU info: {env.cpu_info}",
            f"Memory info: {env.memory_info}",
            f"Relevant pip packages: {env.pip_packages}",
        ]
        return "\n" + "\n".join(lines)

    return pretty_print(
        SystemEnv(
            torch_version=torch.__version__,
            lightning_version=safe_version("lightning"),
            lightning_fabric_version=safe_version("lightning-fabric"),
            is_debug_build=str(getattr(torch.version, "debug", "Unknown")),
            cuda_compiled_version=getattr(torch.version, "cuda", "None"),
            python_version=sys.version.replace("\n", " "),
            python_platform=platform.platform(),
            os=platform.platform(),
            libc_version="-".join(platform.libc_ver()) if sys.platform.startswith("linux") else "N/A",
            is_cuda_available=str(torch.cuda.is_available()),
            cuda_runtime_version=getattr(torch.version, "cuda", "No CUDA"),
            cudnn_version=get_cudnn_version(),
            is_mps_available=str(hasattr(torch.backends, "mps") and torch.backends.mps.is_available()),
            mps_device_count=str(1 if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else 0),
            device_info=get_device_info(),
            pip_packages=pip_str,
            cpu_info=get_cpu_info(),
            memory_info=get_memory_info(),
        )
    )


def ascii_logo(pad: int | None = None) -> str:
    """Get the ASCII logo.

    Args:
        pad: Padding to add to the logo. Default is ``None``.

    Returns:
        logo_str: The ASCII logo as a string.
    """

    logo_str = """

                                                     ███████                                        
                                                    ███████████                                     
                                                     ███████  ██████████████     █████              
                █████████████████                    ███████               ████████████             
             █████             █████                ██     ██                   █████████           
           ████                   ████             ██       ██     ███             ██   ████        
         ███                        ███           ██        ███ █████████  ██       ██     ████████ 
        ███       ███████████████     ███       ███          ███████████████         ██       █████ 
       ███    ██████████████████████   ███   █████          ██████████████████       ██     ███     
       ██   ██████████████████████████  ██   ████████████████████████████████         ███ ███       
      ███  ███████  █████████  ███████  ███     ██        █████████████████████████████████         
      ███  ███████   ████████  ████████  ██      ██          ████████████████        ██████         
      ███  ███████████████████████████   ██       ██        ██████████████████        ████          
     ████   ██████████████████████████   ██        ██       ████████████████         ██             
      ████   ███████████████████████     ██        ███    ███████████████ ███        █              
      ██████                            ███         ███████      █ ███     ██       ██              
       ███████        ██████           ███         ███████         ███      ██     ██               
        ██████████                  █████████████  █████████       ██        ███  ██                
       █████████████████████████████████       ██    ████   ████  ███          █████                
     ███ █████████████████████████    ██      ███     █         █████████████████████               
   ████ ████     ██████████           ██  █████      ██       ████████         █████                
  ███   ████                          ███████      ████  █████                                      
 ███    ████                          ████        ███████                                           
 ██    █████                          ██           █████                                            
 ████████████                        ███                                                            
         ████                       ███                                                             
          █████                    ███                                                              
            █████                 ███                                                               
              ██████████     ██████                                                                 
                 ██████████████                                                                     
                                                                                                    
                                                                                                    
                  ████    ██████                ██████                                              
                  █████  ███████               ███████                                              
                    █    ████                  ████                                                 
      ███████████  ███ █████████  ████████   ████████  ████████   ████████████████    ████████      
    █████████████  ███ ████████  ███████████ ████████ ███████████ █████████████████  ███████████    
    ████    █████  ███   ████   ████    ████   ████  ████    ████ ████   ████  ████ ████    ████    
   ████      ████  ███   ████   ████     ████  ████  ████    ████ ████   ████  ████ ████     ███    
    ████    █████  ███   ████   ████    ████   ████  ████    ████ ████   ████  ████ █████   ████    
     ████████████  ███   ████    ██████████    ████   ██████████  ████   ████  ████  ██████████     
       ████   ██                    ████                 ████                           ████        

"""

    prefix = " " * pad if pad is not None else ""
    padded = "\n".join(prefix + line if line.strip() else "" for line in logo_str.splitlines())
    return padded
