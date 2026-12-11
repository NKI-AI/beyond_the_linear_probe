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
"""Trainers for CTFM framework.

The trainers are the main entry point for the CTFM framework.
They are responsible for:

    - Training and validating the model(s)
    - Setting up the optimizer and learning rate scheduler
    - Handling the training and validation loops
    - Handling the forward pass
    - Handling the backward pass
    - Handling the optimizer step
    - Handling the learning rate scheduler step
    - Handling the hook events
    - Handling loss computation
"""

import logging
from collections import OrderedDict
from contextlib import ExitStack
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import torch
import torch.nn as nn
from lightning.fabric import Fabric
from torch.utils.data import DataLoader

from ctfm.common.additional_model_call import AdditionalModelCall
from ctfm.data.data import TrainerData
from ctfm.engine.engine_state import EngineState
from ctfm.engine.hooks import HookContext, HookEvent, HookManager
from ctfm.inference.validator import Validator
from ctfm.losses.base import CTFMLoss, LossResult
from ctfm.losses.loss_utils import MissingLossType, compute_and_sum_losses
from ctfm.metrics.base import CTFMMetric
from ctfm.type_aliases import PathLikeStr
from ctfm.utils import empty_device_cache, is_oom_error
from ctfm.visualization.base import BaseVisualizer

__all__ = ["Trainer", "ValidationSettings"]


MAX_OOM_RETRIES = 5


@dataclass
class ValidationSettings:
    """Validation settings for Trainer.

    Args:
        validation_interval: How often to run validation (in iterations).
        compute_losses: Whether to compute losses during validation.
        metrics: List of metrics to compute during validation.
        visualizations: Optional list of visualizers to generate during validation.
    """

    validation_interval: int
    compute_losses: bool = False
    metrics: Sequence[CTFMMetric] | None = None
    visualizations: Sequence[BaseVisualizer] | None = None

    def __post_init__(self) -> None:
        if self.validation_interval <= 0 or self.validation_interval % 10 != 0:
            raise ValueError("Validation interval must be a positive multiple of 10.")
        if not self.compute_losses and self.metrics is None and self.visualizations is None:
            raise ValueError(
                "Either compute_losses must be True or metrics or visualizations must be provided. "
                "Otherwise pass None for validation_settings to disable validation."
            )


class Trainer:
    """Base class for all trainers.

    Args:
        optimizer: The optimizer to use.
        data: The data to use.
        num_iterations: The number of iterations to train for.
        lr_scheduler: The learning rate scheduler to use. Default is :obj:`None`.
        gradient_clipping: The gradient clipping to use. Default is ``0.0``.
        gradient_accumulation_steps: The gradient accumulation steps to use. Default is ``1``.
        validation_interval: The validation interval to use. Default is :obj:`None`.
        losses: The losses to use. Default is :obj:`None`.
        validation_settings: The validation settings to use. Default is :obj:`None`.
        additional_model_calls: The additional model calls to use. Default is :obj:`None`.

    Note:
        Child classes must implement the following methods:
            - :func:`_forward_pass`
            - :func:`_compute_loss`
    """

    def __init__(
        self,
        optimizer: Callable[[Iterable], torch.optim.Optimizer],
        data: TrainerData,
        num_iterations: int,
        lr_scheduler: Callable[[torch.optim.Optimizer], Any] | None = None,
        gradient_clipping: float = 0.0,
        gradient_accumulation_steps: int = 1,
        losses: list[CTFMLoss] | None = None,
        validation_settings: ValidationSettings | None = None,
        additional_model_calls: list[AdditionalModelCall] | None = None,
    ):
        """Inits :class:`Trainer`.

        Args:
            optimizer: The optimizer factory to use. Default is :obj:`None`.
            data: The data to use.
            num_iterations: The number of iterations to train for.
            lr_scheduler: The learning rate scheduler to use. Default is :obj:`None`.
            gradient_clipping: The gradient clipping to use. Default is ``0.0``.
            gradient_accumulation_steps: The gradient accumulation steps to use. Default is ``1``.
            losses: The losses to use. Default is :obj:`None`.
            validation_settings: The validation settings to use (includes interval, metrics, etc.). Default is :obj:`None`.
            additional_model_calls: The additional model calls to use. Default is :obj:`None`.
        """
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")

        self._optimizer_fn = optimizer
        self._lr_scheduler_fn = lr_scheduler

        self._data = data
        self._num_iterations = num_iterations
        self._gradient_clipping = gradient_clipping
        self._gradient_accumulation_steps = gradient_accumulation_steps

        # Validation settings
        self._validation = validation_settings
        self._validator: Validator | None = None  # Validator will be instantiated after fabric

        # Additional model calls
        self._additional_model_calls = additional_model_calls or []

        # Loss functions
        self._losses = losses or []

        # Class attributes to be set by the engine
        self._fabric: Fabric | None = None  # Set by calling `trainer.fabric = your_fabric`

        self._model: nn.Module | None = None  # Set by calling `trainer.model = your_model`
        self._additional_models: dict[str, nn.Module] = {}  # Set by calling `trainer.additional_models = your_models`

        self._optimizer: torch.optim.Optimizer | None = None  # Need to have setup the model (& additional models) first
        self._lr_scheduler: torch.optim.lr_scheduler.LRScheduler | None = None  # Need to have setup the optimizer first

        # Experiment directory - this is a placeholder that needs to be set by the engine.
        self._experiment_dir: PathLikeStr | None = None

        # Hook integration - this is a placeholder that needs to be set by the engine.
        self._hook_manager: HookManager | None = None

        # Engine state - this is a placeholder that needs to be set by the engine.
        self._engine_state: EngineState | None = None

        # Batch size - this is a placeholder that needs to be set once dataloader is initialized.
        self._batch_size: int | None = None

        # Debug mode - this is a placeholder that needs to be set by the engine. By default, this is :obj:`False`.
        self._debug: bool = False

    # --- Properties ---

    @property
    def num_iterations(self) -> int:
        """Number of training iterations.

        This will return the private attribute `_num_iterations` set by the constructor.

        Returns:
            Number of training iterations.
        """
        return self._num_iterations

    @property
    def data(self) -> TrainerData:
        """Data containing train & validation datasets, dataloaders.

        This will return the private attribute ``_data`` set by the constructor.

        Returns:
            Data containing train & validation datasets, dataloaders.
        """
        return self._data

    @property
    def gradient_clipping(self) -> float:
        """Gradient clipping.

        This will return the private attribute ``_gradient_clipping`` set by the constructor.

        Returns:
            Gradient clipping.
        """
        return self._gradient_clipping

    @property
    def gradient_accumulation_steps(self) -> int:
        """Gradient accumulation steps.

        This will return the private attribute ``_gradient_accumulation_steps`` set by the constructor.

        Returns:
            Gradient accumulation steps.
        """
        return self._gradient_accumulation_steps

    @property
    def losses(self) -> list[CTFMLoss]:
        """Loss functions.

        This will return the private attribute ``_losses`` set by the constructor.

        Returns:
            List of loss function objects.
        """
        return self._losses

    @property
    def validation(self) -> ValidationSettings | None:
        """Validation settings (includes interval, metrics, losses, visualizations).

        Returns:
            ValidationSettings instance, or None if validation is disabled.
        """
        return self._validation

    @property
    def validator(self) -> Validator:
        """Validator responsible for running validation loops."""
        if self._validator is None:
            raise ValueError(
                "Validator is not initialized. This should be set automatically when fabric is assigned. "
                "Make sure `trainer.fabric = fabric` has been called."
            )
        return self._validator

    @validator.setter
    def validator(self, validator: Validator) -> None:
        """Set the validator.

        If the validator is already set, this method will overwrite it.

        Args:
            validator: The validator instance to set.
        """
        if self._validator is not None:
            self.logger.warning("Validator is not None. Overwriting previously set validator.")
        self._validator = validator

    @property
    def device(self) -> torch.device:
        """Device.

        This will return the private attribute ``_device`` set by the engine.

        Returns:
            Device.
        """
        if self._fabric is None:
            raise ValueError("Fabric is not set. Assign it via `trainer.fabric = fabric`.")
        return self._fabric.device

    @property
    def model(self) -> nn.Module:
        """Model.

        This will return the private attribute ``_model`` set by the engine.

        Returns:
            The main model.
        """
        if self._model is None:
            raise ValueError("Model is not set. Assign it via `trainer.model = model`.")
        return self._model

    @model.setter
    def model(self, model: nn.Module) -> None:
        """Set the model.

        If the model is already set, this method will overwrite it.

        This method should be called by the engine (e.g. ``trainer.model = model``).

        Args:
            model: The model to set.
        """
        if self._model is not None:
            self.logger.warning("Model is not None. Overwriting previously set model.")
        self._model = model

    @property
    def optimizer(self) -> torch.optim.Optimizer:
        """Optimizer.

        This will return the private attribute ``_optimizer`` set by the engine.

        Returns:
            The optimizer.
        """
        if self._optimizer is None:
            raise RuntimeError("Optimizer has not been initialized. Call `setup_components()` first.")
        return self._optimizer

    @property
    def lr_scheduler(self) -> torch.optim.lr_scheduler.LRScheduler | None:
        """Learning rate scheduler.

        This will return the private attribute ``_lr_scheduler`` set by the engine.

        Returns:
            The learning rate scheduler.
        """
        return self._lr_scheduler

    @property
    def engine_state(self) -> EngineState:
        """Engine state.

        This will return the private attribute ``_engine_state`` set by the engine.

        Returns:
            The engine state.
        """
        if self._engine_state is None:
            raise ValueError(
                "Engine state is not set. This needs to be set by the engine. "
                "Please set `trainer.engine_state = your_engine_state`."
            )
        return self._engine_state

    @engine_state.setter
    def engine_state(self, engine_state: EngineState) -> None:
        """Set the engine state.

        If the engine state is already set, this method will overwrite it.

        This method should be called by the engine (e.g. ``trainer.engine_state = engine_state``).

        Args:
            engine_state: The engine state to set.
        """
        if self._engine_state is not None:
            self.logger.warning("Engine state is not None. Overwriting previously set engine state.")
        self._engine_state = engine_state

    @property
    def additional_models(self) -> dict[str, nn.Module]:
        """Additional models.

        This will return the private attribute ``_additional_models`` set by the engine.

        Returns:
            The additional models.
        """
        return self._additional_models

    @additional_models.setter
    def additional_models(self, models: dict[str, nn.Module]) -> None:
        """Set the additional models.

        If the additional models are already set, this method will overwrite them.

        This method should be called by the engine (e.g. ``trainer.additional_models = models``).

        Args:
            models: The additional models to set.
        """
        if self._additional_models:
            self.logger.warning("Overwriting previously set additional models.")
        self._additional_models = models

    @property
    def experiment_dir(self) -> PathLikeStr:
        """Experiment directory.

        This will return the private attribute ``_experiment_dir`` set by the engine.

        Returns:
            The experiment directory.
        """
        if self._experiment_dir is None:
            raise ValueError(
                "Experiment directory is not set. This needs to be set by the engine. "
                "Please set `trainer.experiment_dir = your_experiment_dir`."
            )
        return self._experiment_dir

    @experiment_dir.setter
    def experiment_dir(self, experiment_dir: PathLikeStr) -> None:
        """Set the experiment directory.

        If the experiment directory is already set, this method will overwrite it.

        This method should be called by the engine (e.g. ``trainer.experiment_dir = experiment_dir``).

        Args:
            experiment_dir: The experiment directory to set.
        """
        if self._experiment_dir is not None:
            self.logger.warning("Experiment directory is not None. Overwriting previously set experiment directory.")
        self._experiment_dir = experiment_dir

    @property
    def hook_manager(self) -> HookManager:
        """Hook manager.

        This will return the private attribute ``_hook_manager`` set by the engine.

        Returns:
            The hook manager.
        """
        if self._hook_manager is None:
            raise ValueError(
                "Hook manager is not set. This needs to be set by the engine. "
                "Please set `trainer.hook_manager = your_hook_manager`."
            )
        return self._hook_manager

    @hook_manager.setter
    def hook_manager(self, hook_manager: HookManager) -> None:
        """Set the hook manager.

        If the hook manager is already set, this method will overwrite it.

        This method should be called by the engine (e.g. ``trainer.hook_manager = hook_manager``).

        Args:
            hook_manager: The hook manager to set.
        """
        if self._hook_manager is not None:
            self.logger.warning("Hook manager is not None. Overwriting previously set hook manager.")
        self._hook_manager = hook_manager

    @property
    def fabric(self) -> Fabric:
        """Fabric.

        This will return the private attribute ``_fabric`` set by the engine.

        Returns:
            The fabric instance.
        """
        if self._fabric is None:
            raise ValueError("Fabric is not set. Assign it via `trainer.fabric = fabric`.")
        return self._fabric

    @fabric.setter
    def fabric(self, fabric: Fabric) -> None:
        """Set the fabric.

        If the fabric is already set, this method will overwrite it.

        Args:
            fabric: The fabric instance to set.
        """
        if self._fabric is not None:
            self.logger.warning("Fabric is not None. Overwriting previously set fabric.")
        self._fabric = fabric

    @property
    def debug(self) -> bool:
        """Debug mode flag.

        When enabled, additional metrics are logged including centering statistics
        and per-rank metrics in distributed training.

        Returns:
            Whether debug mode is enabled.
        """
        return self._debug

    @debug.setter
    def debug(self, debug: bool) -> None:
        """Set debug mode.

        This method should be called by the engine (e.g. ``trainer.debug = True``).

        Args:
            debug: Whether to enable debug mode.
        """
        self._debug = debug

    @property
    def batch_size(self) -> int:
        """Batch size.

        This will return the private attribute ``_batch_size`` set once dataloader is initialized.

        Returns:
            The batch size.
        """
        if self._batch_size is None:
            raise ValueError(
                "Batch size is not set. This needs to be set by the engine. "
                "Please set `trainer.batch_size = batch_size`."
            )
        return self._batch_size

    @batch_size.setter
    def batch_size(self, batch_size: int) -> None:
        """Set the batch size.

        This method should be called by the engine (e.g. ``trainer.batch_size = batch_size``).

        Args:
            batch_size: The batch size to set.
        """
        if self._batch_size is not None:
            self.logger.warning("Batch size is not None. Overwriting previously set batch size.")
        self._batch_size = batch_size

    # --- Setup methods ---

    def setup_components(self) -> None:
        """Set up the optimizer and learning rate scheduler with the current model(s)."""

        self.logger.info("Setting up trainer components...")

        self.setup_optimizer()
        self.setup_lr_scheduler()
        self.setup_validator()

    def setup_optimizer(self) -> None:
        """Set up the optimizer."""
        if self._optimizer_fn is None:
            raise ValueError(
                "Optimizer function (trainer.optimizer_fn) is not set. "
                "Please set it via `trainer.optimizer = your_optimizer_fn`."
            )

        self.logger.info("Setting up the optimizer: %s", self._optimizer_fn)

        if self._model is None:
            raise RuntimeError("Cannot set up optimizer without a model. Assign it via `trainer.model = your_model`.")

        # Prefer model-provided param groups (backbone/head LR split, decay exclusions).
        get_groups = getattr(self.model, "get_optimizer_param_groups", None)
        if callable(get_groups):
            base_lr = float(getattr(self._optimizer_fn, "learning_rate", 1.0e-4))
            base_wd = float(getattr(self._optimizer_fn, "weight_decay", 0.0))
            params = get_groups(base_lr=base_lr, base_wd=base_wd)
            if not params:
                raise RuntimeError("model.get_optimizer_param_groups() returned no trainable parameters.")
            self.logger.info("Using model.get_optimizer_param_groups(): %d groups.", len(params))
        else:
            params = list(self.model.parameters())
            if self._additional_models:
                for model in self._additional_models.values():
                    params.extend(model.parameters())
        self._optimizer = self._optimizer_fn(params)
        # Suppress type error; fabricoptimizer is torch.optim.Optimizer
        self._optimizer = self.fabric.setup_optimizers(self._optimizer)  # type: ignore

    def setup_lr_scheduler(self) -> None:
        """Set up the learning rate scheduler.

        If the learning rate scheduler is not set, this method does nothing.
        """
        if self._lr_scheduler_fn is not None:
            if self._optimizer is None:
                raise RuntimeError(
                    "Cannot set up scheduler without an optimizer. Assign it via `trainer.setup_optimizer()` first."
                )
            self.logger.info("Setting up the learning rate scheduler: %s", self._lr_scheduler_fn)

            self._lr_scheduler = self._lr_scheduler_fn(self.optimizer)

    def setup_validator(self) -> None:
        """Set up the validator if validation settings are set."""
        if self._validation is not None:
            self.logger.info("Setting up validator...")

            self._validator = Validator(
                forward_fn=self._forward_pass,
                loss_fn=self._losses if self._validation.compute_losses else None,
                metrics=self._validation.metrics,
                visualizations=self._validation.visualizations,
            )

            # Set fabric on validator given that it is set on the trainer
            if self._fabric is not None:
                self._validator.fabric = self._fabric
            else:
                raise ValueError(
                    "Fabric is not set. Assign it via `trainer.fabric = fabric` before setting the validator."
                )

    def get_optimizer_params(self, prefix: str = "") -> dict[str, float]:
        """Get the learning rates of the optimizer.

        Args:
            prefix: Prefix for the log directory.

        Returns:
            A dictionary of learning rates and weight decay values for each parameter group of the optimizer.
            The keys are of the form "<prefix>/lr_group_<idx>" and "<prefix>/wd_group_<idx>".
        """
        param_groups = getattr(self.optimizer, "param_groups")

        prefix = f"{prefix}/" if prefix else ""

        log_dir = OrderedDict()
        if len(param_groups) > 1:
            # Log all groups
            for idx, group in enumerate(param_groups):
                lr_val = group.get("lr", None)
                if lr_val is not None:
                    log_dir[f"{prefix}lr_group_{idx}"] = float(lr_val)
                wd_val = group.get("weight_decay", None)
                if wd_val is not None:
                    log_dir[f"{prefix}wd_group_{idx}"] = float(wd_val)
        else:
            lr_val = param_groups[0].get("lr", None)
            wd_val = param_groups[0].get("weight_decay", None)
            if lr_val is not None:
                log_dir[f"{prefix}lr"] = float(lr_val)
            if wd_val is not None:
                log_dir[f"{prefix}wd"] = float(wd_val)

        return log_dir

    def trigger_hook_event(self, event: HookEvent, **kwargs) -> None:
        r"""Trigger a hook event with the current context.

        Args:
            event: The event to trigger.
            \*\*kwargs: Context to pass to the hook event as kwargs.
        """
        if self._hook_manager is not None:

            # Get experiment directory from trainer if available
            experiment_dir = getattr(self, "_experiment_dir", None)
            checkpoint_dir = None
            if experiment_dir:
                checkpoint_dir = Path(experiment_dir) / "checkpoints"
                # Create checkpoint directory if it doesn't exist
                checkpoint_dir.mkdir(parents=True, exist_ok=True)

            # Create a context with checkpoint directory
            context = HookContext(
                trainer=self,
                model=self.model,
                optimizer=self.optimizer,
                lr_scheduler=self.lr_scheduler,
                additional_models=self.additional_models,
                experiment_dir=self.experiment_dir,
                checkpoint_dir=checkpoint_dir,
                fabric=self.fabric,
                debug=self.debug,
                **kwargs,
            )
            self._hook_manager.trigger_event(event, context)

    # --- Checkpoint integration (trainer-specific state) ---

    def get_checkpoint_state(self) -> dict[str, Any]:
        """Return trainer-specific state to be saved in checkpoints.

        Base implementation returns an empty dict. Trainer subclasses can override
        to persist non-model state (e.g. custom schedulers, running statistics).
        """
        return {}

    def load_checkpoint_state(self, state: dict[str, Any]) -> None:
        """Restore trainer-specific state previously produced by :meth:`get_checkpoint_state`.

        Base implementation is a no-op.
        """
        return None

    # --- Training specific methods ---

    def train(
        self,
        train_dataloader: DataLoader,
        val_dataloaders: list[DataLoader] | None = None,
        start_iteration: int = 0,
    ) -> None:
        """Run training for the specified number of iterations.

        Args:
            train_dataloader: Training dataloader.
            val_dataloaders: Validation dataloaders. None if no validation is to be performed. Default is :obj:`None`.
            start_iteration: Starting iteration number (for resuming training). Default is ``0``.
        """

        self.logger.info("Starting training for %d iterations from iteration %d", self.num_iterations, start_iteration)

        # Trigger training start event
        self.trigger_hook_event(HookEvent.TRAINING_START)

        # Set models to training mode
        self.model.train()
        for model in self.additional_models.values():
            model.train()

        # Set batch size now that we have access to the dataloader
        self.batch_size = train_dataloader.batch_size or 1

        # Training loop
        train_iter = iter(train_dataloader)
        num_oom_retries = 0
        for iteration in range(start_iteration + 1, self.num_iterations + 1):
            # Update engine state iteration. This is tied to the engine
            self.engine_state.iteration = iteration

            # Trigger iteration start event
            self.trigger_hook_event(HookEvent.ITERATION_START, iteration=iteration)

            # One iteration = one successfully processed batch. On OOM we fetch the
            # next batch and retry the *same* iteration number, so periodic
            # validation / checkpoint iterations are never skipped.
            while True:
                try:
                    batch = next(train_iter)
                except Exception as e:
                    self.trigger_hook_event(
                        HookEvent.EXCEPTION,
                        iteration=iteration,
                        where="train:train_dataloader",
                        exception=e,
                    )
                    raise e

                # Forward pass
                try:
                    loss, metrics = self.train_iteration(batch, iteration)
                    break

                # Handle out of memory errors. If OOM, we retry up to MAX_OOM_RETRIES times.
                except RuntimeError as e:
                    if is_oom_error(e):
                        num_oom_retries += 1
                        if num_oom_retries > MAX_OOM_RETRIES:
                            self.trigger_hook_event(
                                HookEvent.EXCEPTION,
                                iteration=iteration,
                                where="train:train_iteration",
                                exception=e,
                                message=f"Out of memory error. Retried {MAX_OOM_RETRIES} times.",
                            )
                            raise RuntimeError(f"Out of memory error. Retried {MAX_OOM_RETRIES} times.") from e
                        empty_device_cache(self.device)
                        self.trigger_hook_event(
                            HookEvent.ERROR,
                            iteration=iteration,
                            where="train:train_iteration",
                            error=e,
                            message=f"Out of memory error. Retrying {num_oom_retries}/{MAX_OOM_RETRIES}...",
                        )
                        continue
                    self.trigger_hook_event(
                        HookEvent.EXCEPTION,
                        iteration=iteration,
                        where="train:train_iteration",
                        exception=e,
                        message=f"Runtime exception but not out of memory.",
                    )
                    raise e

                # Handle other exceptions
                except Exception as e:
                    self.trigger_hook_event(
                        HookEvent.EXCEPTION,
                        iteration=iteration,
                        where="train:train_iteration",
                        exception=e,
                    )
                    raise e

            # Reset num_oom_retries if we recovered from an OOM error
            if num_oom_retries > 0:
                self.logger.info(
                    f"Recovered from out of memory error in {num_oom_retries} retries. "
                    "Resetting `num_oom_retries` to 0."
                )
                num_oom_retries = 0

            # Run validation if validation options are set and we've reached the interval
            if self._validation is not None and iteration % self._validation.validation_interval == 0:
                if val_dataloaders is not None:
                    # Validation is logged via validation end and train iteration end hooks
                    val_metrics = self.validate(val_dataloaders)

                    metrics = {**metrics, **val_metrics}  # Combine train and validation metrics

            self.trigger_hook_event(
                HookEvent.ITERATION_END,
                iteration=iteration,
                loss=loss,
                metrics=metrics,
            )

        self.logger.info("Training completed")

        # Trigger training end event
        self.trigger_hook_event(
            HookEvent.TRAINING_END,
            iteration=(
                start_iteration if start_iteration == self.num_iterations else iteration
            ),  # This is in case we resume training from the last iteration
            hyperparameters=self._hyperparameters(),
        )

    def train_iteration(self, batch: dict[str, Any], iteration: int) -> tuple[torch.Tensor, dict[str, float]]:
        """Execute one training iteration.

        Args:
            batch: Training batch data containing input, target data, etc.
            iteration: Current iteration number.

        Returns:
            Total loss and metrics containing the total loss and the metrics to log.
        """

        # Gradient accumulation logic. Iterations are 1-based, so a cycle of
        # ``N`` micro-batches is [kN+1, ..., (k+1)N] and the optimizer steps at
        # iteration (k+1)N. Periodic checkpoints at multiples of N therefore
        # always sit on an optimizer-step boundary.
        # True if this is the very first micro-batch in the accumulation cycle
        is_first_microbatch = ((iteration - 1) % self.gradient_accumulation_steps) == 0

        # True if this is the last micro-batch in the accumulation cycle
        is_last_microbatch = (iteration % self.gradient_accumulation_steps) == 0

        # True if we are still accumulating gradients (i.e. not stepping optimizer yet)
        is_accumulating = not is_last_microbatch

        if is_first_microbatch:
            # Zero gradients
            self.optimizer_zero_grad()

        batch = self.fabric.to_device(batch)

        with ExitStack() as stack:
            # Suppress type error; fabric wrapped model is _FabricModule and nn.Module
            stack.enter_context(self.fabric.no_backward_sync(self.model, enabled=is_accumulating))  # type: ignore
            for model in self.additional_models.values():
                # Suppress type error; fabric wrapped models are _FabricModule and nn.Module
                stack.enter_context(self.fabric.no_backward_sync(model, enabled=is_accumulating))  # type: ignore

            # Forward pass
            outputs = self._forward_pass(batch, iteration)

            # Compute loss
            loss_result = self._compute_loss(outputs, batch, iteration)

            # Backward pass. Scale by the accumulation steps so the accumulated
            # gradient is the mean over the cycle (gradient clipping then acts on
            # the same scale regardless of ``gradient_accumulation_steps``).
            self.loss_backward(loss_result.total / self.gradient_accumulation_steps)

        if is_last_microbatch:
            # Gradient clipping
            self.clip_gradients()

            # Optimizer step
            self.optimizer_step()

            # LR scheduler step
            self.scheduler_step()

        # Gather loss and metrics for logging
        metrics = loss_result.to_log(prefix="train")

        # Add trainer-specific auxiliary metrics
        auxiliary_metrics = self.get_auxiliary_metrics(prefix="train")
        if auxiliary_metrics:
            metrics.update(auxiliary_metrics)

        # Add optimizer parameters
        lr_wd_params = self.get_optimizer_params(prefix="train")
        metrics.update(lr_wd_params)

        return loss_result.total, metrics

    # --- Helper methods ---

    def optimizer_zero_grad(self) -> None:
        """Zero gradients."""
        self.optimizer.zero_grad()

    def clip_gradients(self) -> None:
        """Clip gradients if gradient clipping is configured."""
        if self.gradient_clipping > 0:
            # include main + all additional models in a single module for norm computation
            composite = (
                self.model
                if not self._additional_models
                else nn.ModuleList([self.model, *self._additional_models.values()])
            )
            self.fabric.clip_gradients(composite, self.optimizer, max_norm=self.gradient_clipping)

    def optimizer_step(self) -> None:
        """Perform an optimizer step."""
        self.optimizer.step()

    def scheduler_step(self) -> None:
        """Perform a scheduler step if a scheduler is defined."""
        if self.lr_scheduler is not None:
            self.lr_scheduler.step()

    def loss_backward(self, loss: torch.Tensor) -> None:
        """Perform the loss backward pass.

        Args:
            loss: Loss tensor.
        """
        self.fabric.backward(loss)

    def compute_losses(
        self,
        losses: list[CTFMLoss] | None,
        context: dict[str, Any],
        *,
        arg_bindings: dict[Any, dict[str, str]] | None = None,
        missing: MissingLossType = MissingLossType.ERROR,
    ) -> LossResult:
        """Compute and sum all configured losses using the shared context.

        This method uses the new loss computation system to evaluate all losses
        configured for this trainer against a shared context dictionary.

        Args:
            losses: The losses to compute.
            context: Shared pool of arguments (e.g., ``{"pred": ..., "target": ..., "outputs": ...}``).
            arg_bindings: Per-loss alias mapping from compute-parameter -> context-key. Default is :obj:`None`.
            missing: If :class:`MissingLossType.ERROR`, raise when a required param is missing.
                If :class:`MissingLossType.SKIP`, silently skip that loss. Default is :class:`MissingLossType.ERROR`.

        Returns:
            The (weighted) sum over all successfully evaluated losses.
        """
        if not losses:
            # No losses configured - return zero loss
            self.logger.warning("No losses configured - returning zero loss")
            zero = torch.tensor(0.0, requires_grad=True)
            return LossResult.from_unweighted(zero)

        return compute_and_sum_losses(
            losses=losses,
            context=context,
            arg_bindings=arg_bindings,
            missing=missing,
            prefix_components=False,
        )

    # --- Helper methods for forward pass ---
    @staticmethod
    def expose_model_output_in_context(
        context: dict[str, Any],
        model_output: Any,
        output_key: str | None = None,
        output_key_map: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Expose model output fields/keys in context for use with arg_bindings.

        This allows users to bind to specific fields/keys instead of just the output key.
        Automatically handles dataclass, dict, and tensor outputs.

        Args:
            context: The context dictionary to populate.
            model_output: The model output (tensor, dataclass, or dict).
            output_key: The key to store the full output under.
            output_key_map: The mapping from model output fields/keys to context keys.

        Examples:
            If model returns a dataclass with field "normalized_cls_token":
            - context["main_model_output"] = full dataclass
            - context["normalized_cls_token"] = field value

            If model returns a dict {"logits": ..., "features": ...}:
            - context["main_model_output"] = full dict
            - context["logits"] = ...
            - context["features"] = ...

            If model returns a tensor and output_key="main_model_output" is provided:
            - context["main_model_output"] = tensor
        """
        if is_dataclass(model_output) and not isinstance(model_output, type):
            # Model returned a dataclass (e.g., VisionTransformerOutput).
            # Expose each field as a separate context key.
            for field in fields(model_output):
                value = getattr(model_output, field.name, None)
                if value is not None:
                    # setdefault only sets if key doesn't exist
                    if output_key_map and field.name in output_key_map:
                        context.setdefault(output_key_map[field.name], value)
                    else:
                        context.setdefault(field.name, value)
        elif isinstance(model_output, dict):
            # Model returned a dict-like object.
            # Expose each key as a separate context key.
            for k, v in model_output.items():
                # setdefault only sets if key doesn't exist (won't overwrite batch keys)
                if output_key_map and k in output_key_map:
                    context.setdefault(output_key_map[k], v)
                else:
                    context.setdefault(k, v)
        # If none of the above, only expose the output key
        else:
            if output_key is not None:
                context.setdefault(output_key, model_output)
        return context

    def run_additional_models(self, context: dict[str, Any]) -> dict[str, Any]:
        """Run additional models explicitly, in order, as configured.

        Args:
            context: The context dictionary containing inputs and outputs.

        Raises:
            ValueError: If additional_models exist but no additional_model_calls are configured.
            KeyError: If a referenced model doesn't exist in additional_models.
        """
        calls: list[AdditionalModelCall] | None = getattr(self, "_additional_model_calls", None)

        if self.additional_models and not calls:
            raise ValueError(
                f"{self.__class__.__name__} received additional_models={list(self.additional_models.keys())} "
                "but no `additional_model_calls` were configured. "
                "Please configure explicit calls in the trainer config."
            )

        if not calls:
            return context

        for call in calls:
            if call.model_name not in self.additional_models:
                raise KeyError(
                    f"{self.__class__.__name__} additional_model_calls references '{call.model_name}', "
                    f"but available additional_models are: {list(self.additional_models.keys())}"
                )
            module = self.additional_models[call.model_name]

            if call.input_kwargs is not None:
                inputs = {}
                for arg, key in call.input_kwargs.items():
                    if key not in context:
                        raise KeyError(
                            f"{self.__class__.__name__} additional_model_calls expects context key '{key}' "
                            f"for argument '{arg}' when calling '{call.model_name}'."
                        )
                    inputs[arg] = context[key]
                out = module(**inputs)
            else:
                # Default to main_model_output if input_key not specified
                inp = call.input_key if call.input_key is not None else "main_model_output"
                if inp not in context:
                    raise KeyError(
                        f"{self.__class__.__name__} additional_model_calls expects context key '{inp}' "
                        f"when calling '{call.model_name}'."
                    )
                out = module(context[inp])

            context = self.expose_model_output_in_context(
                context,
                out,
                output_key=call.output_key,
                output_key_map=call.output_key_map,
            )

        return context

    # --- Abstract methods needed to be implemented by subclass trainers ---

    def _forward_pass(self, batch: dict[str, Any], iteration: int | None = None) -> dict[str, Any]:
        """Forward pass of the training iteration.

        Args:
            batch: Training batch data containing input, target data, etc.
            iteration: Current iteration number. :obj:`None` for validation. Default is :obj:`None`.

        Returns:
            Training outputs.

        Raises:
            NotImplementedError: If the method is not implemented by the subclass.

        Note:
            Subclasses must implement this method.
        """
        raise NotImplementedError("Subclasses Trainer must implement this method")

    def get_auxiliary_metrics(self, prefix: str = "") -> dict[str, float]:
        """Get trainer-specific auxiliary metrics for logging.

        Subclasses can override this method to return additional metrics (e.g., temperature, momentum)
        that should be logged alongside loss and other metrics.

        Args:
            prefix: Prefix to add to metric names (e.g., "train" or "val"). Default is empty string.

        Returns:
            Dictionary of metric names to values. Empty dict by default.
        """
        return {}

    def _compute_loss(self, outputs: dict[str, Any], batch: dict[str, Any], iteration: int) -> LossResult:
        """Compute the loss for the given batch and model outputs.

        Args:
            outputs: Model outputs dictionary-like object returned by :meth:`_forward_pass`, containing:
                - Main model output (stored as "main_model_output" and exposed fields)
                - Additional model outputs (from `additional_model_calls`)
            batch: Training batch data containing input, target data, etc.
            iteration: Current iteration number.

        Returns:
            Loss result containing the total loss and the losses to log.

        Raises:
            NotImplementedError: If the method is not implemented by the subclass.

        Note:
            Subclasses must implement this method.
        """
        raise NotImplementedError("Subclasses Trainer must implement this method")

    def validate(self, val_dataloaders: list[DataLoader]) -> dict[str, float]:
        """Validate the model on the given validation dataloaders.

        Args:
            val_dataloaders: Validation dataloaders.

        Returns:
            Validation metrics containing the validation loss and the metrics to log.
                Empty dict if no validation is to be performed.

        Note:
            Loaders are grouped by ``dataset.split``. ``val`` / ``val_train`` are the
            selection split (logged as ``val/``). ``test`` / ``val_holdout`` are the
            reported split (logged as ``test/``). Each group is one pass so a joint
            task list is aggregated inside the split and the two splits are not mixed.
        """
        self.logger.info("Starting validation...")

        # Set models to evaluation mode
        self.model.eval()
        for model in self.additional_models.values():
            model.eval()

        self.trigger_hook_event(HookEvent.VALIDATION_START, iteration=getattr(self.engine_state, "iteration", None))

        val_metrics: dict[str, float] = {}
        primary_loss = None
        primary_outputs: dict[str, Any] = {}
        visualizations: dict[str, Any] = {}
        combined_records: list[dict[str, Any]] = []

        grouped: dict[str, list[DataLoader]] = {"val": [], "test": []}
        for loader in val_dataloaders:
            dataset = getattr(loader, "dataset", None)
            split_name = str(getattr(dataset, "split", "val"))
            key = "test" if split_name in ("test", "val_holdout") else "val"
            grouped[key].append(loader)
        eval_groups = [(name, loaders) for name, loaders in grouped.items() if loaders]

        for prefix, dls in eval_groups:
            validation_result = self.validator.validate(val_dataloaders=dls)
            if validation_result.metrics is not None:
                val_metrics.update(validation_result.metrics.to_log(prefix))
            if validation_result.losses is not None:
                val_metrics.update(validation_result.losses.to_log(prefix))
            for rec in validation_result.per_case_records or []:
                row = dict(rec)
                row["split"] = prefix
                combined_records.append(row)
            if prefix == "val":
                primary_loss = validation_result.total_loss if validation_result.total_loss is not None else None
                primary_outputs = {
                    "per_case_records": combined_records,
                    "metrics_all": validation_result.metrics_all,
                    "losses_all": validation_result.losses_all,
                }
                if validation_result.visualizations is not None:
                    visualizations = {
                        f"{prefix}/{name}": result for name, result in validation_result.visualizations.items()
                    }
        if combined_records:
            primary_outputs["per_case_records"] = combined_records

        # Trigger validation event with metrics and optional visualizations
        self.trigger_hook_event(
            HookEvent.VALIDATION_END,
            iteration=getattr(self.engine_state, "iteration", None),
            metrics=val_metrics,
            loss=primary_loss,
            outputs=primary_outputs,
            visualizations=visualizations,
        )

        # Set models back to training mode
        self.model.train()
        for model in self.additional_models.values():
            model.train()

        return val_metrics

    def _hyperparameters(self) -> dict[str, Any]:
        """Hyperparameters of the trainer.

        Returns:
            Hyperparameters of the trainer in a dictionary.
        """
        hyperparameters = dict()

        # Model
        # TODO: Add model hyperparameters but need to define a get_hyperparameters method for all models,
        # for now just log the class name
        hyperparameters["model"] = self.model.module.__class__.__name__

        # Additional models
        for name, model in self.additional_models.items():
            hyperparameters[f"additional_models.{name}"] = model.module.__class__.__name__

        # Optimizer
        hyperparameters["optimizer"] = self._optimizer_fn.__class__.__name__
        if hasattr(self._optimizer_fn, "get_hyperparameters"):
            # Use getattr to avoid ty call-non-callable on structural type
            for k, v in getattr(self._optimizer_fn, "get_hyperparameters")().items():
                hyperparameters[f"optimizer.{k}"] = v

        # LR scheduler
        if self._lr_scheduler_fn is not None:
            hyperparameters["lr_scheduler"] = self._lr_scheduler_fn.__class__.__name__
            if hasattr(self._lr_scheduler_fn, "get_hyperparameters"):
                for k, v in getattr(self._lr_scheduler_fn, "get_hyperparameters")().items():
                    hyperparameters[f"lr_scheduler.{k}"] = v

        hyperparameters["batch_size"] = self.batch_size
        hyperparameters["num_iterations"] = self.num_iterations
        hyperparameters["gradient_clipping"] = self.gradient_clipping
        hyperparameters["gradient_accumulation_steps"] = self.gradient_accumulation_steps

        return hyperparameters

    def __str__(self) -> str:
        """String representation of the trainer.

        Returns
        -------
        str
            String representation of the trainer.
        """
        str_repr = f"{self.__class__.__name__}("
        str_repr += f"  data={self.data}, "
        str_repr += f"  num_iterations={self.num_iterations}, "
        str_repr += f"  gradient_clipping={self.gradient_clipping}, "
        str_repr += f"  gradient_accumulation_steps={self.gradient_accumulation_steps}, "
        str_repr += f"  validation={self.validation}, "
        str_repr += f"  optimizer={self._optimizer_fn}, "
        str_repr += f"  lr_scheduler={self._lr_scheduler_fn}"
        str_repr += ")"
        return str_repr

    def __repr__(self) -> str:
        """Representation of the trainer.

        Returns
        -------
        str
            Representation of the trainer.
        """
        return self.__str__()
