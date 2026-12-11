"""Fabric creator for CTFM framework."""

from lightning.fabric import Fabric
from lightning.fabric.strategies import DDPStrategy, FSDPStrategy

from ctfm.fabric.fabric_types import (
    FabricAcceleratorType,
    FabricPrecisionType,
    FabricStrategyType,
)


def create_fabric(
    accelerator: FabricAcceleratorType | None = None,
    strategy: FabricStrategyType | None = None,
    precision: FabricPrecisionType | None = None,
    num_devices: int = 1,
    num_nodes: int = 1,
) -> Fabric:
    """Create a Fabric instance for use in main scripts.

    Args:
        accelerator: The accelerator to use. If :obj:`None`,
            will use :attr:`~ctfm.fabric.fabric_types.FabricAcceleratorType.AUTO`.
        strategy: The strategy to use. If :obj:`None`, will use
        strategy: The strategy to use. If :obj:`None`, will use
            :attr:`~ctfm.fabric.fabric_types.FabricStrategyType.AUTO`.
        precision: The precision to use. If :obj:`None`, will use
            :attr:`~ctfm.fabric.fabric_types.FabricPrecisionType.FP32`.
        num_devices: Number of devices to use. Default is ``1``.
        num_nodes: Number of nodes to use. Default is ``1``.

    Returns:
        The instance of :class:`~lightning.fabric.fabric.Fabric`.
    """
    # Set defaults
    if accelerator is None:
        accelerator = FabricAcceleratorType.AUTO
    if strategy is None:
        strategy = FabricStrategyType.AUTO
    if precision is None:
        precision = FabricPrecisionType.FP32

    if strategy == FabricStrategyType.FSDP:
        fabric_strategy: str | FSDPStrategy | DDPStrategy = FSDPStrategy(state_dict_type="full")
    elif strategy == FabricStrategyType.DDP_FIND_UNUSED_PARAMETERS_TRUE:
        # Multi-head / task-conditioned models (e.g. VoCoGridProbe) often leave task-specific
        # parameters without grad in a given step — DDP must mark unused or training errors.
        fabric_strategy = DDPStrategy(find_unused_parameters=True)
    else:
        fabric_strategy = strategy

    fabric = Fabric(
        accelerator=accelerator,
        strategy=fabric_strategy,
        precision=precision,  # type: ignore[arg-type]
        devices=num_devices,
        num_nodes=num_nodes,
    )

    return fabric
