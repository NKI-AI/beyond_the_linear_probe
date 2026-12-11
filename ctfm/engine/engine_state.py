"""Engine state definitions for CTFM framework."""

from dataclasses import dataclass
from typing import Literal

from ctfm.type_aliases import CTFMEnum

__all__ = ["EngineState", "EngineStatus"]


class EngineStatus(CTFMEnum):
    """Engine status."""

    OK = "OK"
    INTERRUPTED = "INTERRUPTED"
    CRASHED = "CRASHED"


@dataclass
class EngineState:
    """Holds the current engine state."""

    iteration: int = 0
    """Current iteration."""
    status: Literal[EngineStatus.OK, EngineStatus.INTERRUPTED, EngineStatus.CRASHED] = EngineStatus.OK
    """Current status."""
    is_training: bool = False
    """Whether the engine is training."""
