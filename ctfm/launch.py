"""General launcher for CTFM experiments.

This module provides a general launcher function that can be imported and used
by other scripts like train.py, eval.py, etc. It handles the Fabric setup and
launches the provided script function.
"""

import logging
from pathlib import Path
from typing import Any, Callable

import torch

from ctfm.config.registry import initialize_registry
from ctfm.fabric.fabric import create_fabric
from ctfm.fabric.fabric_types import (
    FabricAcceleratorType,
    FabricPrecisionType,
    FabricStrategyType,
)

logger = logging.getLogger(__name__)


def launch(
    script_function: Callable[[Any], None],
    args: Any,
    config_path: str | Path,
    accelerator: FabricAcceleratorType | None = None,
    strategy: FabricStrategyType | None = None,
    precision: FabricPrecisionType | None = None,
    num_devices: int = 1,
    num_nodes: int = 1,
) -> None:
    """Launch an experiment with Fabric.

    This will:

        - Initialize the registry
        - Validate the configuration file exists
        - Set the float32 matmul precision
        - Create the :class:`~lightning.fabric.fabric.Fabric` instance with the given arguments
        - Launch the script function with the Fabric instance

    This is the main launcher function that can be used by train.py, eval.py, etc.

    Args:
        script_function: The function to be launched by Fabric. This function should accept ``args`` as parameter and
            will be launched by the Fabric instance.
        args: Arguments to pass to the script function.
        config_path: Path to the configuration YAML file.
        accelerator: The accelerator to use. If None, will use
            :attr:`~ctfm.fabric.fabric_types.FabricAcceleratorType.AUTO`.
        strategy: The strategy to use. If None, will use
            :attr:`~ctfm.fabric.fabric_types.FabricStrategyType.AUTO`.
        precision: The precision to use. If None, will use
            :attr:`~ctfm.fabric.fabric_types.FabricPrecisionType.FP32`.
        num_devices: Number of devices to use. Default is ``1``.
        num_nodes: Number of nodes to use. Default is ``1``.
    """
    # Initialize the registry
    initialize_registry()

    # Validate config file exists
    if not Path(config_path).exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    # Set float32 matmul precision
    torch.set_float32_matmul_precision("medium")  # or "high" if you're optimizing for speed"

    # Create Fabric instance
    fabric = create_fabric(
        accelerator=accelerator,
        strategy=strategy,
        precision=precision,
        num_devices=num_devices,
        num_nodes=num_nodes,
    )

    # Launch the script with Fabric
    # Note: The Environment will handle all logging setup and information display
    fabric.launch(script_function, args)


def launch_with_args(
    script_function: Callable[..., None],
    args: Any,
) -> None:
    """Launch an experiment using arguments from the args object.

    This is a convenience function that extracts Fabric-related arguments
    from the args object and calls :func:`lightning.fabric.launch`.

    Args:
        script_function: The function to be launched by a :class:`~lightning.fabric.Fabric` instance.
        args: Arguments object containing config_path, save_dir, experiment_name,
            and Fabric-related attributes (device, strategy, precision, etc.).
    """
    # Extract arguments from args object
    config_path = getattr(args, "config")

    # Extract Fabric arguments
    accelerator = getattr(args, "device", None)
    strategy = getattr(args, "strategy", None)
    precision = getattr(args, "precision", None)
    num_devices = getattr(args, "num_devices", 1)
    num_nodes = getattr(args, "num_nodes", 1)

    # Validate required arguments
    if config_path is None:
        raise ValueError("args.config is required")

    # Call the main launch function
    launch(
        script_function=script_function,
        args=args,
        config_path=config_path,
        accelerator=accelerator,
        strategy=strategy,
        precision=precision,
        num_devices=num_devices,
        num_nodes=num_nodes,
    )
