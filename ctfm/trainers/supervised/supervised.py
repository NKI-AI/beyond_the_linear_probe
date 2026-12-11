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

from dataclasses import dataclass
from typing import Any

from ctfm.losses.base import LossResult
from ctfm.losses.loss_utils import MissingLossType
from ctfm.trainers.trainer import Trainer


@dataclass
class SupervisedBatchKeys:
    """Names of keys in the batch dict consumed by :class:`SupervisedTrainer`."""

    input_key: str | list[str] | None = "data"
    """Key(s) to use as positional argument(s) to the main model. Default is "data".
    Can be a single string or list of strings. Mutually exclusive with `input_kwargs`."""

    input_kwargs: dict[str, str] | None = None
    """Optional explicit mapping from model forward-parameter names to batch keys.
    Mutually exclusive with `input_key`. Example: {"x": "data", "mask": "mask"}."""

    def __post_init__(self) -> None:
        if self.input_key is not None and self.input_kwargs is not None:
            raise ValueError("SupervisedBatchKeys: `input_key` and `input_kwargs` are mutually exclusive.")
        if self.input_key is None and self.input_kwargs is None:
            raise ValueError("SupervisedBatchKeys: Either `input_key` or `input_kwargs` must be specified.")

    def __str__(self) -> str:
        return f"SupervisedBatchKeys(input_key={self.input_key}, input_kwargs={self.input_kwargs})"

    def __repr__(self) -> str:
        return self.__str__()


class SupervisedTrainer(Trainer):
    """Trainer for supervised learning.

    Args:
        batch_keys: Batch key configuration.
        **kwargs: Additional keyword arguments forwarded to the parent class
            :class:`~ctfm.trainers.trainer.Trainer`.

    """

    def __init__(
        self,
        batch_keys: SupervisedBatchKeys | None = None,
        **kwargs: Any,
    ) -> None:
        """Inits :class:`SupervisedTrainer`.

        Args:
            batch_keys: Batch key configuration. Default is :obj:`None`.
            **kwargs: Additional keyword arguments forwarded to the
                parent class :class:`~ctfm.trainers.trainer.Trainer`.
        """
        super().__init__(**kwargs)
        self._batch_keys = batch_keys or SupervisedBatchKeys()

    def _forward_pass(self, batch: dict[str, Any], iteration: int | None = None) -> dict[str, Any]:
        """Forward pass of :class:`SupervisedTrainer`.

        Args:
            batch: Batch data. Should contain the input data (as defined by `batch_keys.input_key` or
                `batch_keys.input_kwargs`). Should also contain the target data.
            iteration: Current iteration number. :obj:`None` for validation. Default is :obj:`None`.

        Returns:
            Model outputs dictionary containing:
                - Main model output (stored as "main_model_output" and exposed fields)
                - Additional model outputs (from `additional_model_calls`)

        """
        # Track original batch keys to separate model outputs later
        batch_keys = set(batch.keys())

        # Internal context for forward pass (includes batch for model calls)
        context: dict[str, Any] = dict(batch)

        # 1) Run main model
        if self._batch_keys.input_kwargs is not None:
            # Use keyword arguments
            main_out = self.model(**{arg: context[key] for arg, key in self._batch_keys.input_kwargs.items()})
        else:
            # Use positional arguments
            if isinstance(self._batch_keys.input_key, str):
                main_out = self.model(context[self._batch_keys.input_key])
            else:
                # Suppress type error; input_key is list[str], not None, already checked in __post_init__
                main_out = self.model(*[context[k] for k in self._batch_keys.input_key])  # type: ignore

        # Expose model output in context (for additional model calls that might need exposed fields)
        context = self.expose_model_output_in_context(context, main_out, output_key="main_model_output")

        # Run additional models (they use context which has batch + model outputs)
        context = self.run_additional_models(context)

        # Extract only model outputs (everything added to context that wasn't in the original batch)
        outputs: dict[str, Any] = {}
        for key, value in context.items():
            if key not in batch_keys:
                outputs[key] = value

        return outputs

    def _compute_loss(self, outputs: dict[str, Any], batch: dict[str, Any], iteration: int) -> LossResult:
        """Compute the loss for the given batch and model outputs.

        Args:
            outputs: Model outputs dictionary returned by :meth:`_forward_pass`, containing:
                - Main model output (stored as "main_model_output" and exposed fields)
                - Additional model outputs (from `additional_model_calls`)
            batch: Training batch data containing input, target data, etc.
            iteration: Current iteration number. :obj:`None` for validation.

        Returns:
            Loss result containing the total loss and the losses to log.

        """
        # Combine batch and model outputs into context for loss computation
        context: dict[str, Any] = dict(batch)
        context.update(outputs)

        losses = self.losses
        arg_bindings = {loss: getattr(loss, "arg_bindings", {}) for loss in losses}
        return self.compute_losses(
            losses=losses, context=context, arg_bindings=arg_bindings, missing=MissingLossType.SKIP
        )
