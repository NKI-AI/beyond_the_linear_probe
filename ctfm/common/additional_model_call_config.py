"""Additional model call configuration for CTFM framework."""

from pydantic import Field
from typing_extensions import override

from ctfm.config.base import BaseConfig
from ctfm.config.registry import register_config


@register_config
class AdditionalModelCallConfig(BaseConfig):
    """Additional model call configuration.

    This explains how to call an additional model in the trainer.
    """

    model_name: str = Field(..., description="Name of the model inside `additional_models` to call.")
    input_key: str | list[str] | None = Field(
        default="main_model_output",
        description=(
            "Context key (or list of keys) to pass as positional args. "
            "Default 'main_model_output' (the main model output). Use field names for dataclass outputs "
            "(e.g., 'normalized_cls_token') or keys for dict outputs."
        ),
    )
    input_kwargs: dict[str, str] | None = Field(
        default=None,
        description="Optional explicit mapping from forward-arg name -> context key. "
        "Mutually exclusive with `input_key`.",
    )
    output_key: str | None = Field(
        default=None,
        description="Context key to store the output under. Defaults to `model_name` if None.",
    )

    @override
    def extra_validate(self) -> None:
        if self.input_kwargs is not None and self.input_key is not None:
            raise ValueError("AdditionalModelCallConfig: `input_kwargs` and `input_key` are mutually exclusive.")
