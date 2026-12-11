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
from typing import Any, Literal

from pydantic import Field, model_validator
from typing_extensions import override

from ctfm.config.base import BaseConfig
from ctfm.config.registry import register_config
from ctfm.trainers.trainer_config import TrainingConfig
from ctfm.trainers.trainer_types import TrainerType


@register_config
class SupervisedBatchKeysConfig(BaseConfig):
    """Names of the batch keys consumed by :class:`~ctfm.trainers.supervised.supervised.SupervisedTrainer`.

    Defaults match the toy datasets shipped with CTFM.

    This config only handles how to call the main model with batch data.
    Target keys are specified via loss `arg_bindings`, not here.
    """

    input_key: str | list[str] | None = Field(
        default="data",
        description=(
            "Batch key(s) to use as positional argument(s) to the main model. "
            "Can be a single string or list of strings. Mutually exclusive with `input_kwargs`."
        ),
    )
    input_kwargs: dict[str, str] | None = Field(
        default=None,
        description=(
            "Optional explicit mapping from model forward-parameter names to batch keys. "
            "Mutually exclusive with `input_key`. Example: {'x': 'data', 'mask': 'mask'}."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _input_kwargs_clears_positional_key(cls, data: Any) -> Any:
        """If ``input_kwargs`` is set, force ``input_key`` to ``None`` before field defaults.

        Otherwise the default ``input_key=\"data\"`` is applied and validation fails with
        "mutually exclusive" when YAML only specifies ``input_kwargs``.
        """
        if not isinstance(data, dict):
            return data
        if data.get("input_kwargs") is not None:
            out = dict(data)
            out["input_key"] = None
            return out
        return data

    @override
    def extra_validate(self) -> None:
        if self.input_key is not None and self.input_kwargs is not None:
            raise ValueError("SupervisedBatchKeysConfig: `input_key` and `input_kwargs` are mutually exclusive.")
        if self.input_key is None and self.input_kwargs is None:
            raise ValueError("SupervisedBatchKeysConfig: Either `input_key` or `input_kwargs` must be specified.")


@register_config
class SupervisedTrainerConfig(TrainingConfig):
    """Training configuration for supervised learning."""

    name: Literal[TrainerType.SUPERVISED] = TrainerType.SUPERVISED

    batch_keys: SupervisedBatchKeysConfig = Field(
        default_factory=SupervisedBatchKeysConfig,
        description="Declarative mapping of batch keys consumed by the SupervisedTrainer.",
    )
