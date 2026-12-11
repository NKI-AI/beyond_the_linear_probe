"""Data policies for the CTFM framework."""

from dataclasses import dataclass, field
from typing import Literal

from ctfm.type_aliases import CTFMEnum


class PadMode(CTFMEnum):
    """Mode to use for padding.

    Useful for collate function.
    """

    MAX_IN_BATCH = "max_in_batch"
    FIXED = "fixed"
    MULTIPLE_OF = "multiple_of"
    POWER_OF_TWO = "power_of_two"
    CEIL_TO = "ceil_to"


@dataclass
class PadPolicy:
    """Policy to use for padding."""

    mode: Literal[PadMode.MAX_IN_BATCH, PadMode.FIXED, PadMode.MULTIPLE_OF, PadMode.POWER_OF_TWO, PadMode.CEIL_TO] = (
        PadMode.MAX_IN_BATCH
    )
    pad_to: tuple[int, ...] | None = None
    multiple_of: int | None = None
    align: tuple[int, ...] | None = None  # per-dim alignment after mode resolution
    pad_value: float = 0.0


@dataclass
class KeySpec:
    """Behavior hints per key."""

    add_channel_dim: bool = False
    dtype: str | None = None  # e.g., "float32", "bfloat16" (enforced on collate if set)
    contiguous: bool = True  # if True, collate will return contiguous tensors


@dataclass
class FollowSpec:
    """Make a key inherit padding sizes from a reference key (e.g., mask -> image)."""

    follow: str  # name of the reference key


@dataclass
class StagingSettings:
    """Settings to use for staging (accelerator-aware dataloader)."""

    pad_policies: dict[str, PadPolicy] = field(default_factory=lambda: {"data": PadPolicy(mode=PadMode.MAX_IN_BATCH)})
    follows: dict[str, FollowSpec] = field(default_factory=dict)
    default_policy: PadPolicy = field(default_factory=lambda: PadPolicy(mode=PadMode.MAX_IN_BATCH))
