# Copyright 2025 AI for Oncology Research Group. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Additional model call configuration for CTFM framework."""

from dataclasses import dataclass


@dataclass
class AdditionalModelCall:
    """Explicit configuration for calling an additional model during the forward pass.

    This class provides a declarative, configuration-driven way to specify how additional models
    (registered via ``trainer.additional_models`` or ``inferencer.additional_models``) should be called
    during training or inference. It replaces any signature introspection or implicit behavior with
    explicit, YAML-configurable calls.

    Why this exists:

    - Explicitness over magic: Instead of inspecting model signatures to guess how to call them,
      everything is declared in the config. This makes the training/inference pipeline transparent and debuggable.
    - Framework consistency: All behavior should be configurable via YAML, not hidden in code.
    - Multi-trainer support: Different trainers (supervised, self-supervised, etc.) can use the
      same mechanism for calling additional models, ensuring consistency across the framework.
    - Flexibility: Supports both positional arguments (via ``input_key``) and keyword arguments
      (via ``input_kwargs``), allowing any model interface to be called.

    How it works:

    During the forward pass, trainers and inferencers build a shared ``context`` dictionary containing:
    - All batch keys (e.g., ``data``, ``label``)
    - Main model output (stored as ``outputs``, ``x``, ``features``, etc.)
    - Outputs from previous additional model calls

    An ``AdditionalModelCall`` specifies:
    1. Which additional model to call (by name)
    2. What to pass as input (context keys → model arguments)
    3. Where to store the output (context key for the result)

    Example usage:

    Consider a ViT backbone + classification head setup:

    .. code-block:: yaml

        model:
          name: vision_transformer_2d
          # ... ViT config ...

        additional_models:
          classification_head:
            name: feature_mlp
            in_dim: 768
            out_dim: 1000

        trainer:
          additional_model_calls:
            - model_name: classification_head
              input_key: x  # Use context['x'] (ViT output) as input
              output_key: classification_head  # Store result in context['classification_head']
              output_key_map: # Remap the output fields/keys to custom context keys
                features: classification_head_features

        losses:
          - name: cross_entropy
            arg_bindings:
              pred: classification_head  # Loss binds to the additional model output
              target: label


    Args:
        model_name: Name of the model in ``additional_models`` to call.
        input_key: Context key(s) to pass as positional argument(s). Defaults to ``"main_model_output"``.
        input_kwargs: Optional explicit mapping from model forward-parameter names to context keys.
            Mutually exclusive with ``input_key``.
        output_key: Context key to store the model output under. Defaults to ``"output"``.

    Design principles:

    - Ordered execution: Calls are executed in the order specified, allowing chaining
      (model A → model B → model C).
    - Shared context: All outputs are stored in the same context dictionary, making them
      available to subsequent models and losses via ``arg_bindings``.
    - No introspection: No signature inspection or guessing. Everything is explicit.
    - Framework-agnostic: This mechanism can be used by any trainer or inferencer that needs to call
      additional models (supervised, self-supervised, multi-task, etc.).
    """

    model_name: str
    """Name of the model in ``additional_models`` to call."""
    input_key: str | list[str] | None = "main_model_output"
    """Context key(s) to pass as positional argument(s). Defaults to ``"main_model_output"``."""
    input_kwargs: dict[str, str] | None = None
    """Optional explicit mapping from model forward-parameter names to context keys.
    Mutually exclusive with ``input_key``."""
    output_key: str | None = None
    """Context key to store the model output under. If ``None``, defaults to ``model_name_output``."""
    output_key_map: dict[str, str] | None = None
    """Optional mapping from fields/keys of the model output to custom context keys
    (e.g., {"logits": "cls_logits", "features": "vit_features"}). Applied after exposing outputs."""

    def __post_init__(self) -> None:
        """Post-initialization checks."""
        if self.input_key is not None and self.input_kwargs is not None:
            raise ValueError("AdditionalModelCall: `input_key` and `input_kwargs` are mutually exclusive.")
        if self.input_key is None and self.input_kwargs is None:
            raise ValueError("AdditionalModelCall: `input_key` or `input_kwargs` must be specified.")
        if self.output_key is not None and self.output_key_map is not None:
            raise ValueError("AdditionalModelCall: `output_key` and `output_key_map` are mutually exclusive.")
        if self.output_key is None and self.output_key_map is None:
            raise ValueError("AdditionalModelCall: `output_key` or `output_key_map` must be specified.")

    def __str__(self) -> str:
        """String representation of :class:`AdditionalModelCall`.

        Returns:
            The string representation of :class:`AdditionalModelCall`.
        """
        return (
            f"AdditionalModelCall("
            f"    model_name={self.model_name},"
            f"    input_key={self.input_key},"
            f"    input_kwargs={self.input_kwargs},"
            f"    output_key={self.output_key},"
            f"    output_key_map={self.output_key_map},"
            f")"
        )

    def __repr__(self) -> str:
        """String representation of :class:`AdditionalModelCall`.

        Returns:
            The string representation of :class:`AdditionalModelCall`.
        """
        return self.__str__()
