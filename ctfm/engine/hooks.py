"""Hooks system for the CTFM framework.

This module provides a flexible hooks system that allows users to add custom behavior
to different stages of the training process without modifying core training code.
"""

import csv
import json
import logging
import time
import traceback
from abc import ABC
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import wandb
from lightning.fabric import Fabric
from lightning.fabric.loggers import TensorBoardLogger
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from wandb.integration.lightning.fabric import WandbLogger

from ctfm import __version__ as ctfm_version
from ctfm.fabric.fabric_distributed import all_gather_object
from ctfm.type_aliases import CTFMEnum, MinMax, PathLikeStr
from ctfm.utils import git_hash, merge_list_of_dicts, pad_and_stack

__all__ = [
    "CheckpointHook",
    "EarlyStoppingHook",
    "Hook",
    "HookContext",
    "HookEvent",
    "HookException",
    "HookManager",
    "HookTypes",
    "LoggingHook",
    "TensorBoardLoggingHook",
    "TrainingHook",
    "ValidationCaseJsonHook",
    "ValidationHook",
    "WandbLoggingHook",
]


class HookTypes(CTFMEnum):
    """Types of hooks."""

    TRAINING = "training"
    VALIDATION = "validation"
    LOGGING = "logging"
    TENSORBOARD_LOGGING = "tensorboard_logging"
    WANDB_LOGGING = "wandb_logging"
    CHECKPOINT = "checkpoint"
    EARLY_STOPPING = "early_stopping"
    VALIDATION_CASE_JSON = "validation_case_json"


class HookEvent(CTFMEnum):
    """Events that can trigger hooks during training."""

    # Training events
    TRAINING_START = "training_start"
    """Indicates the start of training."""

    TRAINING_END = "training_end"

    """Indicates the end of training."""

    ITERATION_START = "iteration_start"
    """Indicates the start of a training iteration."""

    ITERATION_END = "iteration_end"
    """Indicates the end of a training iteration."""

    # Validation events
    VALIDATION_START = "validation_start"
    """Indicates the start of a validation run (probably within a training iteration)."""

    VALIDATION_END = "validation_end"
    """Indicates the end of a validation run (probably within a training iteration)."""

    # Model events
    MODEL_FORWARD = "model_forward"
    """Indicates the forward pass of the model."""

    MODEL_BACKWARD = "model_backward"
    """Indicates the backward pass of the model."""

    # Optimizer events
    OPTIMIZER_STEP = "optimizer_step"
    """Indicates the step of the optimizer."""

    OPTIMIZER_ZERO_GRAD = "optimizer_zero_grad"
    """Indicates the zeroing of the gradients of the optimizer."""

    # Scheduler events
    LR_SCHEDULER_STEP = "lr_scheduler_step"
    """Indicates the step of the learning rate scheduler."""

    # Checkpoint events
    CHECKPOINT_SAVE = "checkpoint_save"
    """Indicates the saving of a checkpoint."""

    CHECKPOINT_LOAD = "checkpoint_load"
    """Indicates the loading of a checkpoint."""

    # Error events
    ERROR = "error"
    """Indicates an error occurred."""

    EXCEPTION = "exception"
    """Indicates an exception occurred."""


@dataclass
class HookContext:
    """Context object passed to hooks containing current training state.

    This should be passed to all hooks. All attributes are optional, but make sure to
    pass the necessary attributes to each hook.

    Args:
        model: The model (possibly wrapped in a Fabric module).
        optimizer: The optimizer instance.
        lr_scheduler: The learning rate scheduler instance.
        additional_models: Additional models (possibly wrapped in a Fabric module).
        batch: The batch containing the data needed for the forward pass and computation of the loss.
        iteration: The current iteration.
        loss: The loss computed by the model.
        outputs: The outputs of the model.
        metrics: The metrics computed by the model.
        experiment_dir: The directory where the experiment is stored.
        checkpoint_dir: The directory where the checkpoints are stored.
        fabric: The Fabric instance.
        exception: The exception that was raised.
        error: The error message.
        where: The location where the exception or error was raised.
        message: The message of the exception or error.
        hyperparameters: The hyperparameters used for the experiment.`
    """

    # Core components

    trainer: Any | None = None
    """The trainer instance (if provided by the engine/training loop)."""
    model: nn.Module | None = None
    """The model (possibly wrapped in a Fabric module)."""
    optimizer: Optimizer | None = None
    """The optimizer instance."""
    lr_scheduler: LRScheduler | None = None
    """The learning rate scheduler instance."""
    additional_models: dict[str, nn.Module] | None = None
    """Additional models (possibly wrapped in a Fabric module)."""

    # Data
    batch: Any | None = None
    """The batch containing the data needed for the forward pass and computation of the loss."""

    # Training state
    iteration: int | None = None
    """The current iteration."""

    # Metrics and outputs
    loss: torch.Tensor | None = None
    """The loss computed by the model."""
    outputs: Any | None = None
    """The outputs of the model."""
    metrics: dict[str, float] | None = None
    """The metrics computed by the model."""
    visualizations: dict[str, Any] | None = None
    """Optional visualization artifacts to log."""

    # Experiment info
    experiment_dir: PathLikeStr | None = None
    """The directory where the experiment is stored."""
    checkpoint_dir: PathLikeStr | None = None
    """The directory where the checkpoints are stored."""

    # Fabric context
    fabric: Fabric | None = None
    """The Fabric instance."""

    # Error handling
    exception: Exception | None = None
    """The exception that was raised."""
    error: str | None = None
    """The error message."""
    where: str | None = None  # where the exception or error was raised
    """The location where the exception or error was raised."""
    message: str | None = None
    """The message of the exception or error."""

    # Hyperparameters for logging
    hyperparameters: dict[str, Any] | None = None
    """The hyperparameters used for the experiment."""

    # Debug mode flag
    debug: bool = False
    """Whether debug mode is enabled. When True, hooks may log additional metrics."""


class HookException(Exception):
    """Raised when a hook fails.

    Args:
        hook_name: Name of the hook that failed.
        event: Event that triggered the hook.
        original_exception: The original exception that was raised.
    """

    # NOTE: This is a hack. Set to "builtins" so Python omits the module path in tracebacks, printing just
    # "HookError: ..." instead of "ctfm.engine.hooks.HookError: ...". This is purely cosmetic and has
    # no effect on functionality.
    __module__ = "builtins"

    def __init__(self, hook_name: str, event: str, original_exception: Exception) -> None:
        """Inits :class:`HookException`.

        Args:
            hook_name: Name of the hook that failed.
            event: Event that triggered the hook.
            original_exception: The original exception that was raised.
        """
        self.hook_name = hook_name
        self.event = event
        self.original_exception = original_exception

        # Extract where the original exception was raised (last frame of its traceback)
        origin = None
        tb = getattr(original_exception, "__traceback__", None)
        if tb is not None:
            frames = traceback.extract_tb(tb)
            if frames:
                last = frames[-1]
                origin = f"{last.filename}:{last.lineno} in {last.name}"

        # Get full traceback
        full_traceback = traceback.format_exc()

        # Build a message that preserves the original location even if chaining is hidden
        if origin:
            message = (
                f"Hook {hook_name} failed on event {event} "
                f"(caused by {type(original_exception).__name__} at {origin}): "
                f"{original_exception}\n\nFull traceback:\n{full_traceback}"
            )
        else:
            # Fallback if no traceback is available
            message = (
                f"Hook {hook_name} failed on event {event} "
                f"(caused by {type(original_exception).__name__}): "
                f"{original_exception}\n\nFull traceback:\n{full_traceback}"
            )

        super().__init__(message)


class Hook(ABC):
    """Base class for all hooks in the CTFM framework."""

    def __init__(self, name: str | None = None) -> None:
        """Inits :class:`Hook`.

        Args:
            name: Name of the hook. If :obj:`None`, will use the class name. Default is :obj:`None`.
        """
        self.name = name or self.__class__.__name__
        self.logger = logging.getLogger(f"{__name__}.{self.name}")
        self.enabled = True

    def enable(self) -> None:
        """Enable the hook."""
        self.enabled = True
        self.logger.info("%s Hook enabled", self.name)

    def disable(self) -> None:
        """Disable the hook."""
        self.enabled = False
        self.logger.info("%s Hook disabled", self.name)

    def get_events(self) -> list[str]:
        """Automatically detect events from method names."""
        events = []

        # Check for training events
        if hasattr(self, "on_training_start"):
            events.append(HookEvent.TRAINING_START)
        if hasattr(self, "on_training_end"):
            events.append(HookEvent.TRAINING_END)
        if hasattr(self, "on_iteration_start"):
            events.append(HookEvent.ITERATION_START)
        if hasattr(self, "on_iteration_end"):
            events.append(HookEvent.ITERATION_END)

        # Check for validation events
        if hasattr(self, "on_validation_start"):
            events.append(HookEvent.VALIDATION_START)
        if hasattr(self, "on_validation_end"):
            events.append(HookEvent.VALIDATION_END)

        # Check for model events
        if hasattr(self, "on_model_forward"):
            events.append(HookEvent.MODEL_FORWARD)
        if hasattr(self, "on_model_backward"):
            events.append(HookEvent.MODEL_BACKWARD)

        # Check for optimizer events
        if hasattr(self, "on_optimizer_step"):
            events.append(HookEvent.OPTIMIZER_STEP)
        if hasattr(self, "on_optimizer_zero_grad"):
            events.append(HookEvent.OPTIMIZER_ZERO_GRAD)

        # Check for lr_scheduler events
        if hasattr(self, "on_lr_scheduler_step"):
            events.append(HookEvent.LR_SCHEDULER_STEP)

        # Check for checkpoint events
        if hasattr(self, "on_checkpoint_save"):
            events.append(HookEvent.CHECKPOINT_SAVE)
        if hasattr(self, "on_checkpoint_load"):
            events.append(HookEvent.CHECKPOINT_LOAD)

        # Check for error events
        if hasattr(self, "on_error"):
            events.append(HookEvent.ERROR)
        if hasattr(self, "on_exception"):
            events.append(HookEvent.EXCEPTION)

        return events


class HookManager:
    """Manages hooks and their execution during training."""

    def __init__(self) -> None:
        """Inits :class:`HookManager`."""
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
        self.hooks: dict[str, list[Hook]] = {}
        self._setup_default_events()

    def _setup_default_events(self) -> None:
        """Setup default event categories.

        This is done automatically when the :class:`HookManager` is initialized.
        """
        for event in vars(HookEvent).values():
            if isinstance(event, str) and not event.startswith("_"):
                self.hooks[event] = []

    def register_hook(self, hook: Hook, events: list[str]) -> None:
        """Register a hook for specific events.

        This is done automatically when the :class:`HookManager` is initialized.

        Args:
            hook: The hook to register.
            events: List of events this hook should respond to according to :class:`HookEvent`.
        """
        for event in events:
            if event not in self.hooks:
                self.hooks[event] = []
            self.hooks[event].append(hook)
            self.logger.debug("Registered hook %s for event %s", hook.name, event)

    def unregister_hook(self, hook: Hook, events: list[str] | None = None) -> None:
        """Unregister a hook from specific events or all events.

        Args:
            hook: The hook to unregister.
            events: List of events to unregister from according to :class:`HookEvent`.
                If :obj:`None`, unregisters from all events. Default is :obj:`None`.
        """
        if events is None:
            events = list(self.hooks.keys())

        for event in events:
            if event in self.hooks and hook in self.hooks[event]:
                self.hooks[event].remove(hook)
                self.logger.debug("Unregistered hook %s from event %s", hook.name, event)

    def trigger_event(self, event: str, context: HookContext) -> None:
        """Trigger an event and execute all registered hooks.

        Args:
            event: The event to trigger.
            context: Context object containing current training state. See :class:`HookContext`.
        """
        if event not in self.hooks:
            self.logger.warning("No hooks registered for event %s. Skipping...", event)
            return

        for hook in self.hooks[event]:
            if hook.enabled:
                try:
                    # Call the specific method based on the event
                    method_name = f"on_{event}"
                    if hasattr(hook, method_name):
                        method = getattr(hook, method_name)
                        method(context)
                    else:
                        self.logger.warning("Hook %s has no method %s", hook.name, method_name)
                except Exception as e:
                    self.logger.error("Error in hook %s: %s", hook.name, str(e))
                    raise HookException(hook.name, event, e) from e

    def get_hooks_for_event(self, event: str) -> list[Hook]:
        """Get all hooks registered for a specific event.

        Args:
            event: The event name according to :class:`HookEvent`.

        Returns:
            List of hooks registered for the event.
        """
        return self.hooks.get(event, [])


class TrainingHook(Hook):
    """Base class for training-specific hooks."""

    def on_training_start(self, context: HookContext) -> None:
        """Called at the start of training.

        Args:
            context: Context object containing current training state. See :class:`HookContext`.
        """
        pass

    def on_training_end(self, context: HookContext) -> None:
        """Called at the end of training.

        Args:
            context: Context object containing current training state. See :class:`HookContext`.
        """
        pass

    def on_iteration_start(self, context: HookContext) -> None:
        """Called at the start of each iteration.

        Args:
            context: Context object containing current training state. See :class:`HookContext`.
        """
        pass

    def on_iteration_end(self, context: HookContext) -> None:
        """Called at the end of each iteration.

        Args:
            context: Context object containing current training state. See :class:`HookContext`.
        """
        pass


class ValidationHook(Hook):
    """Base class for validation-specific hooks."""

    def on_validation_start(self, context: HookContext) -> None:
        """Called at the start of validation.

        Args:
            context: Context object containing current training state. See :class:`HookContext`.
        """
        pass

    def on_validation_end(self, context: HookContext) -> None:
        """Called at the end of validation.

        Args:
            context: Context object containing current training state. See :class:`HookContext`.
        """
        pass


class ValidationCaseJsonHook(ValidationHook):
    """Write per-case validation predictions.

    CSV columns are ``case_id, split, task, label, logit, probability``.
    ``task`` is included so joint multi-task rows stay identifiable.
    """

    def __init__(self, output_dir: str = "val_case_metrics", write_csv: bool = False, write_json: bool = True) -> None:
        super().__init__()
        self.output_dir = output_dir
        self.write_csv = bool(write_csv)
        self.write_json = bool(write_json)

    @staticmethod
    def _bucket_for_dataset(name: str) -> str:
        n = (name or "").lower()
        if "amos" in n:
            return "amos"
        if "covid" in n:
            return "covid"
        if "luna" in n:
            return "luna"
        return "other"

    def on_validation_end(self, context: HookContext) -> None:
        if context.fabric is None or not context.fabric.is_global_zero:
            return
        if context.experiment_dir is None:
            return
        payload = context.outputs if isinstance(context.outputs, dict) else {}
        records = payload.get("per_case_records")
        if not isinstance(records, list) or len(records) == 0:
            self.logger.info("ValidationCaseJsonHook: no per-case records found, skipping export.")
            return

        iteration = int(context.iteration) if context.iteration is not None else -1
        out_dir = Path(context.experiment_dir) / self.output_dir / f"iter_{iteration:06d}"
        out_dir.mkdir(parents=True, exist_ok=True)

        seg_records = [r for r in records if "dice" in r]
        records = [r for r in records if "dice" not in r]
        if self.write_csv and seg_records:
            # Segmentation runs: one row per (case, class) with the model's whole-volume Dice.
            csv_path = out_dir / "dice.csv"
            with open(csv_path, "w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["case_id", "split", "dataset", "class_index", "dice", "valid"])
                for rec in seg_records:
                    writer.writerow(
                        [
                            rec.get("filename", rec.get("case_id", "")),
                            rec.get("split", ""),
                            rec.get("dataset_name", ""),
                            rec.get("class_index", ""),
                            rec.get("dice", ""),
                            int(bool(rec.get("valid", False))),
                        ]
                    )
            self.logger.info("ValidationCaseJsonHook: wrote %d dice rows to %s", len(seg_records), csv_path)
        if not records:
            return

        if self.write_csv:
            csv_path = out_dir / "logits.csv"
            with open(csv_path, "w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                # task_index disambiguates columns of multi-label cohorts whose
                # samples carry a single dataset-level task_name (e.g. rsna2022_cspine).
                writer.writerow(["case_id", "split", "task", "task_index", "label", "logit", "probability"])
                for rec in records:
                    writer.writerow(
                        [
                            rec.get("filename", rec.get("case_id", "")),
                            rec.get("split", ""),
                            rec.get("task_name", rec.get("disease_name", "")),
                            rec.get("task_index", ""),
                            rec.get("label", ""),
                            rec.get("logit", ""),
                            rec.get("probability", ""),
                        ]
                    )
            self.logger.info("ValidationCaseJsonHook: wrote %d logit rows to %s", len(records), csv_path)

        if not self.write_json:
            return

        buckets: dict[str, list[dict[str, Any]]] = {"amos": [], "covid": [], "luna": [], "other": []}
        for rec in records:
            dataset_name = str(rec.get("dataset_name", ""))
            bucket = self._bucket_for_dataset(dataset_name)
            buckets[bucket].append(rec)

        mapping = {
            "amos": "predictions_amos.json",
            "covid": "predictions_covid.json",
            "luna": "predictions_luna.json",
            "other": "predictions_other.json",
        }
        for bucket, filename in mapping.items():
            if not buckets[bucket]:
                continue
            out_path = out_dir / filename
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "iteration": iteration,
                        "dataset": bucket,
                        "num_cases": len(buckets[bucket]),
                        "cases": buckets[bucket],
                    },
                    f,
                    indent=2,
                )
            self.logger.info("ValidationCaseJsonHook: wrote %d records to %s", len(buckets[bucket]), out_path)


class BaseLoggingHook(TrainingHook):
    """Base class for logging hooks.

    This is a base class for logging hooks (e.g. :class:`LoggingHook` and :class:`TensorBoardLoggingHook`).
    It is not meant to be used directly.
    """

    def __init__(self, log_interval: int = 10, log_metrics: bool = True, log_dir: PathLikeStr = "logs") -> None:
        """Inits :class:`BaseLoggingHook`.

        Args:
            log_interval: How often to log (every ``log_interval`` iterations). Default is ``10``.
            log_metrics: Whether to log metrics. Default is ``True``.
            log_dir: Directory (into ``experiment_dir``) to save ``metrics.json`` file. Default is ``"logs"``.
        """
        super().__init__()
        self.log_interval = log_interval
        self.log_metrics = log_metrics
        self.log_dir = log_dir


class LoggingHook(BaseLoggingHook):
    """Hook for logging training progress.

    This hook logs training progress to a file. It logs:

        - loss (if provided)
        - metrics (if provided)
        - learning rate(s) from the optimizer param groups

    Args:
        log_interval: How often to log (every ``log_interval`` iterations). Default is ``10``.
        log_metrics: Whether to log metrics. Default is ``True``.
        log_dir: Directory (into ``experiment_dir``) to save ``metrics.json`` file. Default is ``"logs"``.
    """

    def __init__(self, log_interval: int = 10, log_metrics: bool = True, log_dir: PathLikeStr = "logs") -> None:
        """Inits :class:`LoggingHook`.

        Args:
            log_interval: How often to log (every ``log_interval`` iterations). Default is ``10``.
            log_metrics: Whether to log metrics. Default is ``True``.
            log_dir: Directory (into ``experiment_dir``) to save ``metrics.json`` file. Default is ``"logs"``.
        """
        super().__init__(log_interval, log_metrics, log_dir)

    def on_training_start(self, context: HookContext) -> None:
        """Create log file on training start.

        Args:
            context: Context object containing current training state. See :class:`HookContext`.
        """
        if context.experiment_dir is None:
            raise ValueError(f"Providing `context.experiment_dir` is required for {self.name}.")
        self.log_file = Path(context.experiment_dir) / self.log_dir / "metrics.json"
        self.log_file.touch(exist_ok=True)

    def _append_json(self, log_dict: dict[str, Any]) -> None:
        """Append one JSON line to the metrics log. A write error is retried twice and then only warned about: the
        checkpoints and per-case metrics are written separately, so a lost log line does not end a run."""
        line = json.dumps(log_dict) + "\n"
        for attempt in range(3):
            try:
                with open(self.log_file, "a") as f:
                    f.write(line)
                return
            except OSError as e:
                if attempt == 2:
                    self.logger.warning("Could not append to %s (%s); log line skipped.", self.log_file, e)
                else:
                    time.sleep(2.0)

    def on_iteration_end(self, context: HookContext) -> None:
        """Log training progress at the end of each iteration.

        This will print to the console and save to the log file.

        Args:
            context: Context object containing ``iteration``, ``loss``, ``metrics``, ``optimizer``,
                ``fabric``, ``trainer``, ``debug``.
        """
        if context.fabric is None:
            raise ValueError(f"Providing `context.fabric` is required for {self.name}.")

        if context.iteration is None or context.iteration % self.log_interval != 0:
            return

        log_dict: dict[str, Any] = {}
        log_dict["iteration"] = context.iteration

        if self.log_metrics and context.metrics:

            metrics = context.metrics

            if context.debug:
                metrics = {f"rank_{context.fabric.global_rank}/{k}": v for k, v in metrics.items()}
                metrics = merge_list_of_dicts(all_gather_object(context.fabric, metrics))

            log_dict.update(metrics)

        # Log to file
        if context.fabric.is_global_zero:
            self._append_json(log_dict)
        context.fabric.barrier()

        log_msg = ", ".join([f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}" for k, v in log_dict.items()])

        # Log to console
        self.logger.info("%s", log_msg)

    def on_error(self, context: HookContext) -> None:
        """Log error if it occurs.

        Args:
            context: Context object containing ``iteration``, ``error``, ``where``, ``message``.
        """
        if context.message is not None:
            self.logger.warning(
                "Error raised at iteration %d: %s at %s: %s",
                context.iteration,
                context.error,
                context.where,
                context.message,
            )
        else:
            self.logger.warning(
                "Error raised at iteration %d: %s at %s", context.iteration, context.error, context.where
            )

    def on_exception(self, context: HookContext) -> None:
        """Log exception if it occurs.

        Args:
            context: Context object containing ``iteration``, ``exception``, ``where``, ``message``.
        """
        if context.exception is None:
            tb = ""
        else:
            tb = "".join(
                traceback.format_exception(
                    type(context.exception),
                    context.exception,
                    context.exception.__traceback__,
                )
            )

        self.logger.warning(
            "Exception raised at iteration %d:\n%s at %s: %s\nTraceback:\n%s",
            context.iteration,
            context.exception,
            context.where,
            context.message if context.message is not None else "",
            tb,
        )

    def on_validation_end(self, context: HookContext) -> None:
        """Log validation metrics.

        Args:
            context: Context object containing ``fabric``, ``iteration``, ``metrics``.
        """
        if not context.metrics:
            return

        log_dict = OrderedDict()
        if context.iteration is not None:
            log_dict["iteration"] = context.iteration
        for name, value in context.metrics.items():
            log_dict[name] = value

        if context.fabric and context.fabric.is_global_zero:
            if hasattr(self, "log_file"):
                self._append_json(log_dict)

        log_msg = ", ".join([f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}" for k, v in log_dict.items()])
        self.logger.info("%s", log_msg)


class TensorBoardLoggingHook(BaseLoggingHook):
    """Hook that logs scalars to TensorBoard.

    Writes to ``experiment_dir/logs/tensorboard`` by default. It logs:

        - hyperparameters (if provided)
        - loss (if provided)
        - metrics (if provided)
        - learning rate(s) from the optimizer param groups

    Args:
        log_interval: How often to log (every ``log_interval`` iterations). Default is ``10``.
        log_metrics: Whether to log metrics. Default is ``True``.
        log_dir: Directory (into ``experiment_dir``) to save ``metrics.json`` file. Default is ``"tensorboard"``.
        name: Name of the hook. Default is ``"tensorboard_logging"``.
        max_hparam_items: Maximum number of hyperparameters to log. Default is ``2000``.
    """

    def __init__(
        self,
        log_interval: int = 10,
        log_metrics: bool = True,
        log_dir: PathLikeStr = "tensorboard",
        name: str = "tensorboard_logging",
        max_hparam_items: int = 2000,  # guardrail for HParams panel
    ) -> None:
        """Inits :class:`TensorBoardLoggingHook`.

        Args:
            log_interval: How often to log (every ``log_interval`` iterations). Default is ``10``.
            log_metrics: Whether to log metrics. Default is ``True``.
            log_dir: Directory (into ``experiment_dir``) to save ``metrics.json`` file. Default is ``"tensorboard"``.
            name: Name of the hook. Default is ``"tensorboard_logging"``.
            max_hparam_items: Maximum number of hyperparameters to log. Default is ``2000``.
        """
        super().__init__(log_interval, log_metrics, log_dir)
        self.name = name
        self.max_hparam_items = max_hparam_items
        self._writer: TensorBoardLogger | None = None  # None until on_training_start is called

    def _collect_all_hparams(self, context: HookContext) -> dict[str, Any]:
        """Collect all hyperparameters from the context.

        Args:
            context: Context object containing ``hyperparameters``. Can include ``model``, ``optimizer``,
            ``lr_scheduler``, ``additional_models``, etc.

        Returns:
            The hyperparameters as a dictionary.
        """
        hp = context.hyperparameters

        # Guardrail: TensorBoard HParams UI can get sluggish with huge dicts
        if hp is not None and len(hp) > self.max_hparam_items:
            # keep a deterministic subset
            items = list(hp.items())[: self.max_hparam_items]
            hp = dict(items)
            hp["__truncated_hparams__"] = True

        if hp is None:
            return {}
        return hp

    def _ensure_writer(self, experiment_dir: PathLikeStr | None) -> None:
        """Ensure a writer is initialized.

        Args:
            experiment_dir: The experiment directory. Can be :obj:`None`.
        """
        if self._writer is not None:
            return
        if experiment_dir is None:
            raise ValueError("TensorBoardLoggingHook requires an experiment_dir in HookContext to initialize writer")

        root_logs_dir = Path(experiment_dir) / "logs" / self.log_dir
        root_logs_dir.mkdir(parents=True, exist_ok=True)
        self._writer = TensorBoardLogger(root_dir=root_logs_dir, name=self.name)
        self.logger.info("Initialized TensorBoardLogger at %s", root_logs_dir)

    def _log_hparams_with_metric(
        self,
        context: HookContext,
        metrics: dict[str, float] | None = None,
        loss_value: float | None = None,
        loss_name: str = "val/loss",
    ) -> None:
        """Log hyperparameters with a metric (loss).

        If loss_value is provided, it will be logged as a metric with the name ``loss_name``.
        If loss_value is not provided, the metrics will be logged with TensorBoard's default metric.

        Args:
            context: Context object containing ``experiment_dir``, ``metrics``, ``loss``, ``loss_name``.
            metrics: The metrics to log. Can be :obj:`None`. Default is :obj:`None`.
            loss_value: The loss value to log. Can be :obj:`None`. Default is :obj:`None`.
            loss_name: The name of the loss. Default is ``"val/loss"``.
        """
        self._ensure_writer(context.experiment_dir)
        hp = self._collect_all_hparams(context)
        out_metrics: dict[str, float] = {}
        if metrics:
            for k, v in metrics.items():
                if isinstance(v, torch.Tensor):
                    out_metrics[k] = float(v.item())
                else:
                    out_metrics[k] = float(v)
        elif loss_value is not None:
            out_metrics[loss_name] = float(loss_value)

        self._writer.log_hyperparams(hp, metrics=out_metrics if out_metrics else None)

    def on_training_start(self, context: HookContext) -> None:
        """Initialize the writer on training start.

        Args:
            context: Context object containing ``experiment_dir``.
        """
        self._ensure_writer(context.experiment_dir)

    def on_iteration_end(self, context: HookContext) -> None:
        """Log training progress at the end of each iteration.

        Args:
            context: Context object containing ``iteration``, ``loss``, ``metrics``, ``optimizer``,
                ``fabric``, ``trainer``, ``debug``.
        """
        if context.fabric is None:
            raise ValueError(f"Providing `context.fabric` is required for {self.name}.")
        if context.iteration is None or context.iteration % self.log_interval != 0:
            return

        self._ensure_writer(context.experiment_dir)

        iteration = int(context.iteration)

        if self.log_metrics and context.metrics:

            log_dict = context.metrics

            if context.debug:
                log_dict = {f"rank_{context.fabric.global_rank}/{k}": v for k, v in log_dict.items()}
                log_dict = merge_list_of_dicts(all_gather_object(context.fabric, log_dict))

            if context.fabric.is_global_zero:
                # Log to TensorBoard
                self._writer.log_metrics(log_dict, step=iteration)

            context.fabric.barrier()

    def on_training_end(self, context: HookContext) -> None:
        """Log hyperparameters with a final metric (loss) at the end of training.

        Args:
            context: Context object containing ``experiment_dir``, ``final_metrics``, ``loss``, ``fabric``.
        """
        if context.fabric is None:
            raise ValueError(f"Providing `context.fabric` is required for {self.name}.")
        if context.fabric.is_global_zero:
            final_metrics = getattr(context, "final_metrics", None)
            final_loss = None
            if final_metrics is None and context.loss is not None:
                final_loss = context.loss.item() if hasattr(context.loss, "item") else float(context.loss)

            # >>> Log *all* model hyperparams (main + additional) with a final metric
            self._log_hparams_with_metric(
                context,
                metrics=final_metrics,
                loss_value=final_loss,
                loss_name="train/loss" if final_metrics is None else "val/loss",
            )

            self._writer.save()
            self._writer.finalize("success")

        context.fabric.barrier()

    def on_validation_end(self, context: HookContext) -> None:
        """Log validation metrics and optional images.

        Args:
            context: Context object containing ``fabric``, ``experiment_dir``, ``iteration``, ``metrics``,
                ``visualizations``.
        """
        if context.fabric is None:
            raise ValueError(f"Providing `context.fabric` is required for {self.name}.")

        self._ensure_writer(context.experiment_dir)
        iteration = int(context.iteration) if context.iteration is not None else None

        if context.fabric.is_global_zero:
            if context.metrics:
                for name, value in context.metrics.items():
                    if isinstance(value, torch.Tensor):
                        scalar = float(value.item())
                    else:
                        scalar = float(value)
                    self._writer.log_metrics({name: scalar}, step=iteration)

            if context.visualizations:
                for name, images in context.visualizations.items():
                    writer = getattr(self._writer, "experiment", None)
                    if isinstance(images, (list, tuple)):
                        images = pad_and_stack([torch.as_tensor(img).float().clamp(0, 1) for img in images])
                    else:
                        images = torch.as_tensor(images)

                    if images.ndim == 3:
                        images = images.unsqueeze(0)
                    images = images.float().clamp(0, 1)

                    log_image_fn = getattr(self._writer, "log_image", None)
                    if log_image_fn is not None:
                        log_image_fn(name, images, step=iteration)
                    elif writer and hasattr(writer, "add_images"):
                        writer.add_images(name, images, global_step=iteration)
                    elif writer and hasattr(writer, "add_image"):
                        if isinstance(images, (list, tuple)):
                            for idx, img in enumerate(images):
                                writer.add_image(f"{name}/{idx}", img, global_step=iteration)
                        else:
                            writer.add_image(name, images, global_step=iteration)
                    else:
                        self.logger.warning("TensorBoard logger does not support image logging for '%s'", name)

        context.fabric.barrier()


class WandbLoggingHook(BaseLoggingHook):
    """Hook that logs scalars and media to Weights & Biases (wandb).

    Uses the Lightning Fabric Logger API: ``WandbLogger`` from
    ``wandb.integration.lightning.fabric`` (same pattern as :class:`TensorBoardLoggingHook`
    with :class:`~lightning.fabric.loggers.TensorBoardLogger`).

    It logs:

        - hyperparameters (if provided, at training start)
        - loss (if provided)
        - metrics (if provided)
        - learning rate(s) from the optimizer param groups (if logged by caller)
        - validation metrics and visualizations (images)

    Args:
        log_interval: How often to log (every ``log_interval`` iterations). Default is ``10``.
        log_metrics: Whether to log metrics. Default is ``True``.
        log_dir: Directory (into ``experiment_dir``) for wandb run files. Default is ``"wandb"``.
        name: Name of the hook. Default is ``"wandb_logging"``.
        project: W&B project name. If :obj:`None`, uses wandb default or ``WANDB_PROJECT``.
        entity: W&B entity (team/user). If :obj:`None`, uses wandb default or ``WANDB_ENTITY``.
        max_hparam_items: Maximum number of hyperparameters to log. Default is ``2000``.
    """

    def __init__(
        self,
        log_interval: int = 10,
        log_metrics: bool = True,
        log_dir: PathLikeStr = "wandb",
        name: str = "wandb_logging",
        project: str | None = None,
        entity: str | None = None,
        max_hparam_items: int = 2000,
    ) -> None:
        """Inits :class:`WandbLoggingHook`.

        Args:
            log_interval: How often to log (every ``log_interval`` iterations). Default is ``10``.
            log_metrics: Whether to log metrics. Default is ``True``.
            log_dir: Directory (into ``experiment_dir``) for wandb run files. Default is ``"wandb"``.
            name: Name of the hook. Default is ``"wandb_logging"``.
            project: W&B project name. If :obj:`None`, uses wandb default.
            entity: W&B entity (team/user). If :obj:`None`, uses wandb default.
            max_hparam_items: Maximum number of hyperparameters to log. Default is ``2000``.
        """
        super().__init__(log_interval, log_metrics, log_dir)
        self.name = name
        self.project = project
        self.entity = entity
        self.max_hparam_items = max_hparam_items
        # When WandbLogger (Fabric) is available: use _writer (Logger API). Else: use _run (direct wandb).
        self._writer: Any = None  # WandbLogger from wandb.integration.lightning.fabric when available
        self._run = None  # wandb.Run when WandbLogger is not available

    def _use_fabric_logger(self) -> bool:
        """Whether to use the Fabric WandbLogger (True) or direct wandb API (False)."""
        return WandbLogger is not None

    def _require_wandb(self) -> None:
        """Ensure wandb is available (required dependency of ctfm)."""
        if wandb is None:
            raise ImportError(
                "The 'wandb' package is required for WandbLoggingHook. "
                "It is a dependency of ctfm; reinstall with: pip install ctfm"
            )

    def _collect_all_hparams(self, context: HookContext) -> dict[str, Any]:
        """Collect all hyperparameters from the context.

        Args:
            context: Context object containing ``hyperparameters``.

        Returns:
            The hyperparameters as a dictionary.
        """
        hp = context.hyperparameters
        if hp is not None and len(hp) > self.max_hparam_items:
            items = list(hp.items())[: self.max_hparam_items]
            hp = dict(items)
            hp["__truncated_hparams__"] = True
        if hp is None:
            return {}
        return hp

    def _ensure_writer(self, context: HookContext) -> None:
        """Ensure a logger is initialized (WandbLogger when available, else direct wandb run)."""
        self._require_wandb()
        if self._writer is not None or (self._run is not None and not self._use_fabric_logger()):
            return
        if context.experiment_dir is None:
            raise ValueError("WandbLoggingHook requires an experiment_dir in HookContext to initialize the run")

        root_dir = Path(context.experiment_dir) / "logs" / self.log_dir
        root_dir.mkdir(parents=True, exist_ok=True)
        root_str = str(root_dir)
        hp = self._collect_all_hparams(context)

        if self._use_fabric_logger() and WandbLogger is not None:
            # WandbLogger (Fabric) may use save_dir and/or root_dir depending on version
            init_kwargs: dict[str, Any] = {
                "name": self.name,
                "save_dir": root_str,
            }
            if self.project is not None:
                init_kwargs["project"] = self.project
            if self.entity is not None:
                init_kwargs["entity"] = self.entity
            self._writer = WandbLogger(**init_kwargs)
            if hp:
                self._writer.log_hyperparams(hp)
            self.logger.info("Initialized WandbLogger (Fabric) at %s", root_str)
        else:
            self._run = wandb.init(
                dir=root_str,
                config=hp,
                project=self.project,
                entity=self.entity,
            )
            self.logger.info("Initialized wandb run at %s", root_str)

    def _log_hparams_with_metric(
        self,
        context: HookContext,
        metrics: dict[str, float] | None = None,
        loss_value: float | None = None,
        loss_name: str = "val/loss",
    ) -> None:
        """Log hyperparameters with a final metric (summary / hparams panel)."""
        out_metrics: dict[str, float] = {}
        if metrics:
            for k, v in metrics.items():
                out_metrics[k] = float(v.item()) if isinstance(v, torch.Tensor) else float(v)
        if loss_value is not None:
            out_metrics[loss_name] = float(loss_value)

        if self._use_fabric_logger() and self._writer is not None:
            hp = self._collect_all_hparams(context)
            self._writer.log_hyperparams(hp)
            if out_metrics and hasattr(self._writer, "experiment") and self._writer.experiment is not None:
                self._writer.experiment.summary.update(out_metrics)
        elif self._run is not None:
            for k, v in out_metrics.items():
                self._run.summary[k] = v

    def on_training_start(self, context: HookContext) -> None:
        """Initialize the wandb run or WandbLogger on training start."""
        if context.fabric is None or not context.fabric.is_global_zero:
            return
        self._ensure_writer(context)

    def on_iteration_end(self, context: HookContext) -> None:
        """Log training metrics at the end of each iteration."""
        if context.fabric is None:
            raise ValueError(f"Providing `context.fabric` is required for {self.name}.")
        if context.iteration is None or context.iteration % self.log_interval != 0:
            return

        iteration = int(context.iteration)
        log_dict: dict[str, Any] = {}

        if self.log_metrics and context.metrics:
            log_dict = dict(context.metrics)
            if context.debug:
                log_dict = {f"rank_{context.fabric.global_rank}/{k}": v for k, v in log_dict.items()}
                log_dict = merge_list_of_dicts(all_gather_object(context.fabric, log_dict))
            log_dict = {k: float(v.item()) if isinstance(v, torch.Tensor) else float(v) for k, v in log_dict.items()}

        if not context.fabric.is_global_zero:
            context.fabric.barrier()
            return

        self._ensure_writer(context)
        if self._writer is not None:
            self._writer.log_metrics(log_dict, step=iteration)
        elif self._run is not None and log_dict:
            wandb.log(log_dict, step=iteration)
        context.fabric.barrier()

    def on_training_end(self, context: HookContext) -> None:
        """Log final metric and finish the wandb run."""
        if context.fabric is None:
            raise ValueError(f"Providing `context.fabric` is required for {self.name}.")
        if context.fabric.is_global_zero:
            final_metrics = getattr(context, "final_metrics", None)
            final_loss = None
            if final_metrics is None and context.loss is not None:
                final_loss = context.loss.item() if hasattr(context.loss, "item") else float(context.loss)
            self._log_hparams_with_metric(
                context,
                metrics=final_metrics,
                loss_value=final_loss,
                loss_name="train/loss" if final_metrics is None else "val/loss",
            )
            if self._writer is not None:
                self._writer.save()
                self._writer.finalize("success")
                self._writer = None
            elif self._run is not None:
                wandb.finish()
                self._run = None
        context.fabric.barrier()

    def on_validation_end(self, context: HookContext) -> None:
        """Log validation metrics and optional images.

        Args:
            context: Context object containing ``fabric``, ``iteration``, ``metrics``, ``visualizations``.
        """
        if context.fabric is None:
            raise ValueError(f"Providing `context.fabric` is required for {self.name}.")

        if not context.fabric.is_global_zero:
            context.fabric.barrier()
            return

        self._ensure_writer(context)
        step = int(context.iteration) if context.iteration is not None else None

        # metrics
        if context.metrics:
            metrics_dict = {
                k: float(v.item()) if isinstance(v, torch.Tensor) else float(v) for k, v in context.metrics.items()
            }
            if self._writer is not None:
                self._writer.log_metrics(metrics_dict, step=step)
            else:
                wandb.log(metrics_dict, step=step)

        # images
        if context.visualizations:
            exp = (
                self._writer.experiment
                if (self._writer is not None and getattr(self._writer, "experiment", None))
                else None
            )
            run = exp if exp is not None else wandb

            for name, images in context.visualizations.items():
                if isinstance(images, (list, tuple)):
                    images = pad_and_stack([torch.as_tensor(img).float().clamp(0, 1) for img in images])
                else:
                    images = torch.as_tensor(images)

                if images.ndim == 3:
                    images = images.unsqueeze(0)  # (1,C,H,W)
                images = images.float().clamp(0, 1)

                img_list = self._to_wandb_images(images)
                run.log({name: img_list}, step=step)

        context.fabric.barrier()

    @staticmethod
    def _to_wandb_images(images: torch.Tensor, captions: list[str] | None = None) -> list[wandb.Image]:
        """Convert images to wandb.Image objects.

        Args:
            images: Tensor of shape :math:`(N,C,H,W)` with float values in :math:`[0,1]` (or any range; we clamp).
            captions: Optional list of captions for each image. If :obj:`None`, no captions are added.

        Returns:
            List of :obj:`wandb.Image` objects.
        """
        images = images.detach().float().clamp(0, 1).cpu()

        # Use uint8 to convert to image (robust + smaller).
        images_u8 = (images * 255.0).round().to(torch.uint8)

        out = []
        n = images_u8.shape[0]
        for i in range(n):
            x = images_u8[i]  # (C,H,W)
            if x.shape[0] in (1, 3, 4):
                x = x.permute(1, 2, 0)  # (H,W,C)
            arr = x.numpy()

            cap = None if captions is None else captions[i]
            out.append(wandb.Image(arr, caption=cap))
        return out


class CheckpointHook(TrainingHook):
    """Hook for saving model checkpoints.

    This hook saves checkpoints at the end of each iteration if the save_interval is met.
    If save_best is True, the best checkpoint is saved based on the monitor_metric.

    Args:
        save_interval: How often to save checkpoints (every N iterations).
        save_best: Whether to save best model based on monitored metric. Default is ``False``.
        monitor_metric: Metric to monitor for best model saving. Default is ``"val_loss"``.
        mode: Whether to minimize (:class:`~ctfm.type_aliases.minmax.MinMax.MIN`) or maximize
            (:class:`~ctfm.type_aliases.minmax.MinMax.MAX`) the monitored metric.
            Default is :class:`~ctfm.type_aliases.minmax.MinMax.MIN`.
        max_checkpoints: Maximum number of checkpoints to keep. Default is ``5``.
    """

    def __init__(
        self,
        save_interval: int = 1000,
        save_best: bool = False,
        monitor_metric: str = "val_loss",
        mode: MinMax = MinMax.MIN,
        max_checkpoints: int = 5,
        best_metrics: list[str] | None = None,
        trainable_only: bool = False,
        keep_iterations: list[int] | None = None,
    ) -> None:
        """Inits :class:`CheckpointHook`.

        Args:
            trainable_only: Save only parameters with ``requires_grad`` (plus buffers) instead of
                the full model. A frozen foundation-model backbone is then not written at every
                save (≈350 MB per TAP-CT checkpoint); such checkpoints load non-strictly.
            keep_iterations: Periodic checkpoints (``model_<iteration>.pt``) that are never
                rotated out by ``max_checkpoints`` (e.g. a stage-1 budget a later run warm-starts from).
            save_interval: How often to save checkpoints (every N iterations).
            save_best: Whether to save best model based on monitored metric. Default is ``False``.
            monitor_metric: Metric to monitor for best model saving. Default is ``"val_loss"``.
            mode: Whether to minimize (:class:`~ctfm.type_aliases.minmax.MinMax.MIN`) or maximize
                (:class:`~ctfm.type_aliases.minmax.MinMax.MAX`) the monitored metric.
                Default is :class:`~ctfm.type_aliases.minmax.MinMax.MIN`.
            max_checkpoints: Maximum number of checkpoints to keep. Default is ``5``.
        """
        super().__init__()
        self.save_interval = save_interval
        self.save_best = save_best
        self.monitor_metric = monitor_metric
        self.mode = mode
        self.max_checkpoints = max_checkpoints
        self.trainable_only = bool(trainable_only)
        self.keep_iterations = {int(i) for i in (keep_iterations or [])}
        self.best_value = float("inf") if mode == MinMax.MIN else float("-inf")
        if best_metrics:
            self.best_metrics = list(best_metrics)
        elif save_best and monitor_metric:
            self.best_metrics = [monitor_metric]
        else:
            self.best_metrics = []
        # Independent high-water marks. A new best for one metric never drops another.
        self.best_values = {
            metric: (float("inf") if mode == MinMax.MIN else float("-inf")) for metric in self.best_metrics
        }
        self.checkpoint_paths = []
        self._best_values_seeded = False

    def _seed_best_values_from_disk(self, checkpoint_dir: Path, iteration: int) -> None:
        """On resume, restore the high-water marks from ``best/best_<metric>.txt``.

        Hook state is not part of the checkpoint, so without this the first
        validation after a resume would overwrite every ``best_*`` file even if
        it is worse than what the run had achieved before it was interrupted.
        Only applied when the first observed iteration is > 1 (i.e. resumed).
        """
        self._best_values_seeded = True
        if iteration <= 1:
            return
        best_dir = checkpoint_dir / "best"
        for metric_name in self.best_metrics:
            safe = metric_name.replace("/", "_").replace("\\", "_").replace(" ", "_")
            info = best_dir / f"best_{safe}.txt"
            if not info.is_file():
                continue
            try:
                for line in info.read_text().splitlines():
                    if line.startswith("best_value:"):
                        value = float(line.split(":", 1)[1].strip())
                        self.best_values[metric_name] = value
                        if metric_name == self.monitor_metric:
                            self.best_value = value
                        self.logger.info("Resumed best %s = %.6f from %s", metric_name, value, info)
            except (OSError, ValueError) as e:
                self.logger.warning("Could not read %s: %s", info, e)

    def on_iteration_end(self, context: HookContext) -> None:
        """Save checkpoint at the end of each iteration if conditions are met.

        Args:
            context: Context object containing ``iteration``, ``checkpoint_dir``, ``metrics``.
        """
        if context.iteration is None:
            return
        if context.checkpoint_dir is None:
            self.logger.warning("No checkpoint directory provided")
            return
        if not self._best_values_seeded:
            self._seed_best_values_from_disk(Path(context.checkpoint_dir), int(context.iteration))

        # Periodic checkpoints rotate. The independent bests below do not.
        if context.iteration % self.save_interval == 0:
            checkpoint_path = Path(context.checkpoint_dir) / f"model_{context.iteration}.pt"
            self._save_checkpoint(context, checkpoint_path)

        # Each best metric is updated only when that metric improves.
        # Fabric save must be entered by every rank, so the decision is gathered.
        if self.save_best and context.metrics and self.best_metrics:
            for metric_name in self.best_metrics:
                if metric_name not in context.metrics:
                    continue
                current_value = context.metrics[metric_name]
                try:
                    current_value = float(current_value)
                except (TypeError, ValueError):
                    continue
                should_save_best = self._is_better_than(metric_name, current_value)
                if context.fabric is not None:
                    local_flag = bool(should_save_best) if context.fabric.is_global_zero else False
                    synced_flags = all_gather_object(context.fabric, local_flag)
                    should_save_best = any(bool(v) for v in synced_flags)
                if not should_save_best:
                    continue
                if context.fabric is None or context.fabric.is_global_zero:
                    self.best_values[metric_name] = current_value
                    if metric_name == self.monitor_metric:
                        self.best_value = current_value
                safe_metric_name = metric_name.replace("/", "_").replace("\\", "_").replace(" ", "_")
                best_dir = Path(context.checkpoint_dir) / "best"
                best_dir.mkdir(parents=True, exist_ok=True)
                best_path = best_dir / f"best_{safe_metric_name}.pt"
                self._save_checkpoint(context, best_path)
                if context.fabric is None or context.fabric.is_global_zero:
                    best_info_path = best_dir / f"best_{safe_metric_name}.txt"
                    with open(best_info_path, "w") as f:
                        f.write(f"monitor_metric: {metric_name}\n")
                        f.write(f"best_value: {current_value}\n")
                        f.write(f"iteration: {context.iteration}\n")
                        f.write(f"checkpoint: {best_path.name}\n")
                    self.logger.info("New best model saved: %s = %.4f", metric_name, current_value)

    def on_training_end(self, context: HookContext) -> None:
        """Save last checkpoint at the end of training.

        Sometimes end of training might coincide with on_iteration_end, so we need to save the last checkpoint
        if it does not exist.

        Args:
            context: Context object containing ``checkpoint_dir``, ``iteration``.
        """
        self._save_last_checkpoint_if_does_not_exist(context, "Training end")

    def on_exception(self, context: HookContext) -> None:
        """Save current checkpoint if exception is raised.

        Args:
            context: Context object containing ``checkpoint_dir``, ``iteration``, ``exception``.
        """
        if context.exception is not None:
            self._save_last_checkpoint_if_does_not_exist(context, "Exception raised")

    def _save_last_checkpoint_if_does_not_exist(self, context: HookContext, reason: str) -> None:
        """Save last checkpoint if it does not exist.

        Sometimes end of training might coincide with on_iteration_end, so we need to save the last checkpoint
        if it does not exist.

        Args:
            context: Context object containing ``checkpoint_dir``, ``iteration``.
            reason: The reason for saving the checkpoint. E.g. ``"Exception raised"`` or ``"Training end"``, etc.
        """
        if context.checkpoint_dir is None:
            self.logger.warning("No checkpoint directory provided")
            return

        last_checkpoint_path = Path(context.checkpoint_dir) / f"model_{context.iteration}.pt"
        if not self.checkpoint_paths or self.checkpoint_paths[-1] != last_checkpoint_path:
            self._save_checkpoint(context, last_checkpoint_path)
            self.logger.info("Saved last checkpoint: %s (reason: %s)", last_checkpoint_path, reason)

    def _save_checkpoint(self, context: HookContext, path: PathLikeStr) -> None:
        """Save a checkpoint to the given path.

        This function will save the following objects to the checkpoint as a dictionary:

            - ``model``
            - ``optimizer``
            - ``lr_scheduler``
            - ``additional_models`` (flattened as ``additional_model.<name>``)
            - ``iteration``
            - ``git_hash`` (from :func:`ctfm.utils.git_hash`)
            - ``ctfm_version`` (from :obj:`ctfm.__version__`)

        Checkpointing happens at the end of each iteration as long as the save_interval is met and the
        number of saved checkpoints is less than max_checkpoints (otherwise the oldest checkpoint is removed).
        If save_best is ``True``, the best checkpoint is saved based on the monitor_metric.

        Note:
            Objects (model, optimizer, lr_scheduler, additional_models) are passed directly to
            ``fabric.save()`` instead of their state_dicts. This allows Fabric to handle
            state dict collection internally, which is required for strategies like FSDP.

        Args:
            context: Context object containing current training state. Checkpointable objects are the following:
                ``model``, ``optimizer``, ``lr_scheduler``, ``additional_models``, ``iteration``, ``git_hash``,
                ``ctfm_version``.
            path: Path to save the checkpoint to.
        """
        try:
            # Pass actual objects to fabric.save() - Fabric handles state_dict() internally.
            # This is required for FSDP and other distributed strategies.
            model_payload: Any = context.model
            if self.trainable_only and context.model is not None:
                model_payload = self._trainable_state_dict(context.model)
            checkpoint: dict[str, Any] = {
                "iteration": context.iteration,
                "model": model_payload,
                "optimizer": context.optimizer,
                "git_hash": git_hash(),
                "ctfm_version": ctfm_version,
                "trainable_only": self.trainable_only,
            }

            if context.lr_scheduler is not None:
                checkpoint["lr_scheduler"] = context.lr_scheduler

            # Flatten additional_models to top-level keys for Fabric to handle properly
            if context.additional_models:
                for name, model in context.additional_models.items():
                    checkpoint[f"additional_model.{name}"] = model

            if context.trainer is not None:
                trainer_state = context.trainer.get_checkpoint_state()
                if trainer_state:
                    checkpoint["trainer"] = trainer_state

            # TODO: Save random state for reproducibility
            # if context.random_state is not None:
            #     checkpoint["random_state"] = context.random_state

            self.logger.info("Saving checkpoint: %s...", path)

            if context.fabric is None:
                raise ValueError(f"Providing `context.fabric` is required for {self.name}.")
            context.fabric.save(Path(path), checkpoint)

            path_obj = Path(path)
            is_best_checkpoint = path_obj.name.startswith("best_")

            # Track only regular iteration checkpoints for pruning/rotation.
            # Best checkpoints should persist and should not be part of max_checkpoints retention.
            if not is_best_checkpoint:
                self.checkpoint_paths.append(path_obj)

            # Update last_checkpoint.txt with the checkpoint filename (not full path)
            if context.checkpoint_dir is not None and not is_best_checkpoint:
                last_checkpoint_file = Path(context.checkpoint_dir) / "last_checkpoint.txt"
                checkpoint_filename = path_obj.name
                try:
                    with open(last_checkpoint_file, "w") as f:
                        f.write(checkpoint_filename)
                    self.logger.info(
                        "Updated last checkpoint file: %s -> %s", last_checkpoint_file, checkpoint_filename
                    )
                except Exception as e:
                    self.logger.warning("Failed to update last_checkpoint.txt: %s", str(e))
                    raise e

            # Keep only the most recent checkpoints (protected iterations never rotate).
            rotatable = [p for p in self.checkpoint_paths if not self._is_protected(p)]
            if len(rotatable) > self.max_checkpoints:
                old_path = rotatable[0]
                self.checkpoint_paths.remove(old_path)
                if old_path.exists():
                    try:
                        if context.fabric is not None and context.fabric.is_global_zero:
                            old_path.unlink()
                    except Exception as e:
                        self.logger.warning(
                            "Failed to delete old checkpoint %s: %s.\nTraceback:\n%s",
                            old_path,
                            str(e),
                            traceback.format_exc(),
                        )

            self.logger.info("Checkpoint saved: %s", path)

        except Exception as e:
            self.logger.error("Failed to save checkpoint: %s", str(e))
            raise e

    def _is_better(self, current_value: float) -> bool:
        """Check if current value is better than best value.

        Args:
            current_value: The current value to check based on the mode.
        """
        return self._is_better_than(self.monitor_metric, current_value)

    def _is_protected(self, path: Path) -> bool:
        """``model_<iteration>.pt`` with an iteration listed in ``keep_iterations``."""
        stem = path.stem
        if not stem.startswith("model_"):
            return False
        try:
            return int(stem[len("model_") :]) in self.keep_iterations
        except ValueError:
            return False

    @staticmethod
    def _trainable_state_dict(model: Any) -> dict[str, Any]:
        """State dict restricted to ``requires_grad`` parameters plus every buffer.

        Fabric's wrapper reports parameters as ``_forward_module.<name>`` but its
        ``state_dict()`` uses the bare ``<name>``; names are normalised before matching
        so the filter works on wrapped and plain modules alike.
        """

        def _bare(name: str) -> str:
            for prefix in ("_forward_module.", "module."):
                while name.startswith(prefix):
                    name = name[len(prefix) :]
            return name

        # remove_duplicate=False: a module aliased under two attributes (e.g. ``backbone``
        # and ``_vit``) must have both names classified, or the alias copy of a frozen
        # backbone would pass as a buffer and be written anyway.
        params = {_bare(name): p for name, p in model.named_parameters(remove_duplicate=False)}
        keep = {name for name, p in params.items() if p.requires_grad}
        out = {}
        for key, value in model.state_dict().items():
            bare = _bare(key)
            if bare in keep or bare not in params:  # trainable parameter, or a buffer
                out[key] = value
        return out

    def _is_better_than(self, metric_name: str, current_value: float) -> bool:
        """Return whether ``current_value`` improves the independent best of ``metric_name``."""
        best_value = self.best_values.get(metric_name, self.best_value)
        if self.mode == MinMax.MIN:
            return current_value < best_value
        return current_value > best_value


class EarlyStoppingHook(TrainingHook):
    """Hook for early stopping based on monitored metric.

    This hook will stop training if the monitored metric does not improve for a given number of iterations.

    Args:
        monitor_metric: Metric to monitor for early stopping. Default is ``"val_loss"``.
        mode: Whether to minimize (:class:`~ctfm.type_aliases.minmax.MinMax.MIN`) or maximize
            (:class:`~ctfm.type_aliases.minmax.MinMax.MAX`) the monitored metric.
            Default is :class:`~ctfm.type_aliases.minmax.MinMax.MIN`.
        patience: Number of iterations to wait before stopping. Default is ``10``.
        min_delta: Minimum change in monitored metric to qualify as an improvement. Default is ``0.0``.
    """

    def __init__(
        self, monitor_metric: str = "val_loss", mode: MinMax = MinMax.MIN, patience: int = 10, min_delta: float = 0.0
    ) -> None:
        """Inits :class:`EarlyStoppingHook`.

        Args:
            monitor_metric: Metric to monitor for early stopping. Default is ``"val_loss"``.
            mode: Whether to minimize (:class:`~ctfm.type_aliases.minmax.MinMax.MIN`) or maximize
                (:class:`~ctfm.type_aliases.minmax.MinMax.MAX`) the monitored metric.
                Default is :class:`~ctfm.type_aliases.minmax.MinMax.MIN`.
            patience: Number of iterations to wait before stopping. Default is ``10``.
            min_delta: Minimum change in monitored metric to qualify as an improvement. Default is ``0.0``.
        """
        super().__init__()
        self.monitor_metric = monitor_metric
        self.mode = mode
        self.patience = patience
        self.min_delta = min_delta
        self.best_value = float("inf") if mode == MinMax.MIN else float("-inf")
        self.wait_count = 0
        self.stopped_iteration = None

    def on_iteration_end(self, context: HookContext) -> None:
        """Check for early stopping at the end of each iteration.

        Args:
            context: Context object containing ``iteration``, ``metrics``.
        """
        if context.metrics is None or self.monitor_metric not in context.metrics:
            return

        current_value = context.metrics[self.monitor_metric]

        if self._is_better(current_value):
            self.best_value = current_value
            self.wait_count = 0
            self.logger.info("Improvement detected: %s = %.4f", self.monitor_metric, current_value)
        else:
            self.wait_count += 1
            self.logger.info("No improvement for %d iterations", self.wait_count)

            if self.wait_count >= self.patience:
                self.stopped_iteration = context.iteration
                self.logger.info("Early stopping triggered after %d iterations without improvement", self.patience)
                # Note: The actual stopping logic should be handled by the training loop

    def _is_better(self, current_value: float) -> bool:
        """Check if current value is better than best value.

        Args:
            current_value: The current value to check based on the mode.
        """
        if self.mode == MinMax.MIN:
            return current_value < (self.best_value - self.min_delta)
        else:
            return current_value > (self.best_value + self.min_delta)
