"""Data policies config for the CTFM framework."""

from typing import Literal

from pydantic import Field

from ctfm.config.base import BaseConfig
from ctfm.config.registry import register_config
from ctfm.data.policies import PadMode


@register_config
class PadPolicyConfig(BaseConfig):
    mode: Literal[PadMode.MAX_IN_BATCH, PadMode.FIXED, PadMode.MULTIPLE_OF, PadMode.POWER_OF_TWO, PadMode.CEIL_TO] = (
        Field(default=PadMode.MAX_IN_BATCH, description="Mode to use for padding (PadMode)")
    )
    pad_to: tuple[int, ...] | None = Field(
        default=None, description="Pad to this size for 'fixed' or 'ceil_to' (partial trailing allowed)."
    )
    multiple_of: int | None = Field(default=None, description="Pad to this multiple for 'multiple_of'.")
    align: tuple[int, ...] | None = Field(default=None, description="Per-dim alignment after mode resolution.")
    pad_value: float = Field(default=0.0, description="Pad value to use for padding.")


@register_config
class KeySpecConfig(BaseConfig):
    """Shape/behavior hints per key. Keep it minimal: simple to use, rich if needed."""

    add_channel_dim: bool = Field(default=False, description="If True, collate will unsqueeze(0).")
    dtype: str | None = Field(default=None, description="Dtype to use for the key (e.g., 'float32', 'bfloat16').")
    contiguous: bool = Field(default=True, description="If True, collate will return contiguous tensors.")


@register_config
class FollowSpecConfig(BaseConfig):
    follow: str = Field(default="", description="Name of the reference key.")


@register_config
class StagingSettingsConfig(BaseConfig):
    pad_policies: dict[str, PadPolicyConfig] | None = Field(default=None, description="Policies to use for padding.")
    follows: dict[str, FollowSpecConfig] | None = Field(default=None, description="Follows to use for the keys.")
    default_policy: PadPolicyConfig = Field(default=PadPolicyConfig(), description="Default policy to use for padding.")
