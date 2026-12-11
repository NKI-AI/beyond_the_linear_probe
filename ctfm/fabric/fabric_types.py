"""Fabric types for CTFM framework.

See https://lightning.ai/docs/fabric/2.5.1/api/generated/lightning.fabric.fabric.Fabric.html for more details.
"""

from ctfm.type_aliases import CTFMEnum


class FabricAcceleratorType(CTFMEnum):
    """Fabric accelerator types."""

    CPU = "cpu"
    GPU = "gpu"
    CUDA = "cuda"
    MPS = "mps"
    TPU = "tpu"
    XPU = "xpu"
    AUTO = "auto"


class FabricStrategyType(CTFMEnum):
    """Fabric strategy types."""

    AUTO = "auto"
    DP = "dp"  # Data Parallel
    DDP = "ddp"  # Distributed Data Parallel
    DDP_SPAWN = "ddp_spawn"  # Distributed Data Parallel Spawn
    DDP_FIND_UNUSED_PARAMETERS_TRUE = "ddp_find_unused_parameters_true"  # DDP with find_unused_parameters=True
    DEEP_SPEED = "deep_speed"  # DeepSpeed
    FSDP = "fsdp"  # Fully Sharded Data Parallel


class FabricPrecisionType(CTFMEnum):
    """Fabric precision types."""

    FP64 = "64"  # Double precision
    FP32 = "32"  # Full precision
    FP16_MIXED = "16-mixed"  # Half precision Automatic Mixed Precision (AMP)
    BF16_MIXED = "bf16-mixed"  # Bfloat16 precision Automatic Mixed Precision
    FP16_TRUE = "16-true"  # Half precision Automatic Mixed Precision
    BF16_TRUE = "bf16-true"  # Bfloat16 precision Automatic Mixed Precision
    TRANSFORMER_ENGINE = "transformer-engine"  # Transformer Engine
    TF_ENGINE_FP16 = "transformer-engine-float16"  # Transformer Engine Float16
