# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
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

"""This module contains the LR schedulers for the CTFM framework.

This module is a wrapper around the PyTorch LR schedulers to make them compatible with the CTFM framework.
"""

import logging
from bisect import bisect_right
from typing import Any, Generic, Type, TypeVar

import torch
from torch import Tensor
from torch.optim.lr_scheduler import LRScheduler as TorchLRScheduler
from typing_extensions import override

from ctfm.lr_schedulers.lr_schedulers_warmup_types import LRSchedulerWarmupMethod
from ctfm.utils.scheduling import cosine_schedule

# NOTE: PyTorch's LR scheduler interface uses names that assume the LR changes only on epoch boundaries.
# We typically use iteration based schedules instead. As a result, "epoch" (e.g., as in self.last_epoch)
# should be understood to mean "iteration" instead.

__all__ = ["SchedulerSpec", "WarmupCosineLRScheduler", "WarmupMultiStepLRScheduler"]


class LRScheduler(TorchLRScheduler):
    """Learning rate scheduler base class for all custom iteration based LR schedulers.

    Args:
        optimizer: The optimizer to schedule the learning rate for.
        last_iteration: The last iteration to schedule the learning rate for. Default is ``-1``.
    """

    def __init__(self, optimizer: torch.optim.Optimizer, last_iteration: int = -1) -> None:
        """Inits :class:`LRScheduler`.

        Args:
            optimizer: The optimizer to schedule the learning rate for.
            last_iteration: The last iteration to schedule the learning rate for. Default is ``-1``.
        """
        super().__init__(optimizer=optimizer, last_epoch=last_iteration)
        self.logger = logging.getLogger(type(self).__name__)

    @property
    def last_iteration(self) -> int:
        """Get the last iteration.

        Useful for compatibility with PyTorch which uses/sets last_epoch instead of last_iteration.

        Returns:
            last_iteration: The last iteration to schedule the learning rate for.
        """
        return self.last_epoch

    @last_iteration.setter
    def last_iteration(self, value: int) -> None:
        """Set the last iteration.

        Useful for compatibility with PyTorch which uses/sets last_epoch instead of last_iteration.

        Args:
            value: The last iteration to schedule the learning rate for.
        """
        self.last_epoch = value

    @override
    def state_dict(self) -> dict:
        """Returns the state of the scheduler as a dict.

        Uses PyTorch's implementation to ensure all internal scheduler fields
        (_step_count, _last_lr, base_lrs, last_epoch, ...) are captured, then
        converts Enum values to strings for pickle-free serialization.
        """
        from enum import Enum

        sd = super().state_dict()

        # Be explicit: never serialize runtime-only fields.
        sd.pop("logger", None)
        sd.pop("optimizer", None)  # super() already excludes it, but keep safe.

        # Convert enums to their value for pickle-free / JSON-friendly serialization.
        for k, v in list(sd.items()):
            if isinstance(v, Enum):
                sd[k] = v.value

        return sd

    @override
    def load_state_dict(self, state_dict: dict) -> None:
        """Loads the scheduler's state.

        Supports:
        - New format (based on PyTorch scheduler state_dict)
        - Old format from this project (self.__dict__ dump with enums as strings)
        """
        sd = dict(state_dict)  # don't mutate caller's dict

        # Backward compat: old checkpoints may have "last_iteration" instead of "last_epoch".
        if "last_epoch" not in sd and "last_iteration" in sd:
            sd["last_epoch"] = sd.pop("last_iteration")

        # Warmup enum: accept either enum instance or string.
        if "warmup_method" in sd and isinstance(sd["warmup_method"], str):
            sd["warmup_method"] = LRSchedulerWarmupMethod(sd["warmup_method"])

        # Some older dumps might include these; super().load_state_dict will ignore unknown keys
        # only if we strip them (it does a direct update internally).
        sd.pop("logger", None)
        sd.pop("optimizer", None)

        # Let PyTorch restore its internal bookkeeping correctly.
        super().load_state_dict(sd)

        # Re-create runtime-only logger after loading.
        self.logger = logging.getLogger(type(self).__name__)

    def __str__(self) -> str:
        """Return a string representation of the scheduler.

        Returns:
            A string representation of the scheduler.
        """
        params = ", ".join(f"{k}={v!r}" for k, v in self.__dict__.items() if k not in {"logger"})
        return f"{self.__class__.__name__}({params})"

    def __repr__(self) -> str:
        """Return a string representation of the scheduler.

        Same as :meth:`__str__`.

        Returns:
            A string representation of the scheduler.
        """
        return f"{self.__class__.__name__}({self.__str__()})"


class _WarmupMultiStepLRScheduler(LRScheduler):
    """Warmup Multi Step Learning Rate Scheduler.

    Args:
        optimizer: The optimizer to schedule the learning rate for.
        lr_step_size: The step size for changing the learning rate.
        num_iterations: he number of iterations to schedule the learning rate for.
        gamma: The gamma to schedule the learning rate for. Default is ``0.1``.
        warmup_factor: The warmup factor to schedule the learning rate for. Default is ``0.001``.
        warmup_iterations: The warmup iterations to schedule the learning rate for. Default is ``1000``.
        warmup_method: The warmup method to schedule the learning rate for.
            Either :class:`LRSchedulerWarmupMethod.CONSTANT` or :class:`LRSchedulerWarmupMethod.LINEAR`.
            Default is :class:`LRSchedulerWarmupMethod.LINEAR`.
        last_iteration: The last iteration to schedule the learning rate for. Default is ``-1``.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        lr_step_size: int,
        num_iterations: int,
        gamma: float = 0.1,
        warmup_factor: float = 0.001,
        warmup_iterations: int = 1000,
        warmup_method: LRSchedulerWarmupMethod = LRSchedulerWarmupMethod.LINEAR,
        last_iteration: int = -1,
    ) -> None:
        """Inits :class:`_WarmupMultiStepLRScheduler`.

        Args:
            optimizer: The optimizer to schedule the learning rate for.
            lr_step_size: The step size for changing the learning rate.
            num_iterations: he number of iterations to schedule the learning rate for.
            gamma: The gamma to schedule the learning rate for. Default is ``0.1``.
            warmup_factor: The warmup factor to schedule the learning rate for. Default is ``0.001``.
            warmup_iterations: The warmup iterations to schedule the learning rate for. Default is ``1000``.
            warmup_method: The warmup method to schedule the learning rate for.
                Either :class:`LRSchedulerWarmupMethod.CONSTANT` or :class:`LRSchedulerWarmupMethod.LINEAR`.
                Default is :class:`LRSchedulerWarmupMethod.LINEAR`.
            last_iteration: The last iteration to schedule the learning rate for. Default is ``-1``.
        """
        # Create milestones for the scheduler from lr_step_size to num_iterations with step size lr_step_size
        self.milestones = list(range(lr_step_size, num_iterations, lr_step_size))

        self.gamma = gamma
        self.warmup_factor = warmup_factor
        self.warmup_iterations = warmup_iterations
        self.warmup_method = warmup_method

        super().__init__(optimizer=optimizer, last_iteration=last_iteration)

    def get_lr(self) -> list[float | Tensor]:
        """Get the learning rate for the current iteration.

        This overrides the base class method to use the last iteration instead of the last epoch.

        Returns:
            The learning rate for the current iteration.
        """
        warmup_factor = _get_warmup_factor_at_iteration(
            self.warmup_method,
            self.last_iteration,
            self.warmup_iterations,
            self.warmup_factor,
        )
        return [
            base_lr * warmup_factor * self.gamma ** bisect_right(self.milestones, self.last_iteration)
            for base_lr in self.base_lrs
        ]

    def _compute_values(self) -> list[float | Tensor]:
        """Compute the learning rate for the current iteration.

        Returns:
            The learning rate for the current iteration.
        """
        return self.get_lr()

    def __str__(self) -> str:
        """Return a string representation of the scheduler.

        Returns:
            A string representation of the scheduler.
        """
        params = ",\n".join(f"\t{k}={v!r}" for k, v in self.__dict__.items())
        return f"{self.__class__.__name__}(\n{params}\n)"

    def __repr__(self) -> str:
        """Return the representation of the scheduler.

        Returns:
            A string representation of the scheduler.
        """
        return self.__str__()


class _WarmupCosineLRScheduler(LRScheduler):
    """Warmup Cosine Learning Rate Scheduler.

    Args:
        optimizer: The optimizer to schedule the learning rate for.
        max_iterations: The maximum number of iterations to schedule the learning rate for.
        warmup_factor: The warmup factor to schedule the learning rate for. Default is ``0.001``.
        warmup_iterations: The warmup iterations to schedule the learning rate for. Default is ``1000``.
        warmup_method: The warmup method to schedule the learning rate for.
            Either :class:`LRSchedulerWarmupMethod.CONSTANT` or :class:`LRSchedulerWarmupMethod.LINEAR`.
            Default is :class:`LRSchedulerWarmupMethod.LINEAR`.
        last_iteration: The last iteration to schedule the learning rate for. Default is ``-1``.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        max_iterations: int,
        warmup_factor: float = 0.001,
        warmup_iterations: int = 1000,
        warmup_method: LRSchedulerWarmupMethod = LRSchedulerWarmupMethod.LINEAR,
        end_lr: float = 0.0,
        last_iteration: int = -1,
    ) -> None:
        """Inits :class:`_WarmupCosineLRScheduler`.

        Args:
            optimizer: The optimizer to schedule the learning rate for.
            max_iterations: The maximum number of iterations to schedule the learning rate for.
            warmup_factor: The warmup factor to schedule the learning rate for. Default is ``0.001``.
            warmup_iterations: The warmup iterations to schedule the learning rate for. Default is ``1000``.
            warmup_method: The warmup method to schedule the learning rate for.
                Either :class:`LRSchedulerWarmupMethod.CONSTANT` or :class:`LRSchedulerWarmupMethod.LINEAR`.
                Default is :class:`LRSchedulerWarmupMethod.LINEAR`.
            last_iteration: The last iteration to schedule the learning rate for. Default is ``-1``.
        """
        self.max_iterations = max_iterations
        self.warmup_factor = warmup_factor
        self.warmup_iterations = warmup_iterations
        self.warmup_method = warmup_method
        self.end_lr = end_lr
        super().__init__(optimizer=optimizer, last_iteration=last_iteration)

    def get_lr(self) -> list[float | Tensor]:
        """Get the learning rate for the current iteration.

        This overrides the base class method to use the last iteration instead of the last epoch.

        Returns:
            The learning rate for the current iteration.
        """
        if self.last_iteration < self.warmup_iterations:
            warmup_factor = _get_warmup_factor_at_iteration(
                self.warmup_method,
                self.last_iteration,
                self.warmup_iterations,
                self.warmup_factor,
            )
            return [base_lr * warmup_factor for base_lr in self.base_lrs]

        return [
            cosine_schedule(
                float(base_lr),
                self.last_iteration - self.warmup_iterations,
                self.max_iterations - self.warmup_iterations,
                # a group whose peak is below end_lr (deep layer-wise decay) decays to its own peak, never rises
                min(self.end_lr, float(base_lr)),
            )
            for base_lr in self.base_lrs
        ]

    def _compute_values(self) -> list[float | Tensor]:
        """Compute the learning rate for the current iteration.

        Returns:
            The learning rate for the current iteration.
        """
        return self.get_lr()


# A TypeVar bound to your real schedulers
W = TypeVar("W", bound=LRScheduler)
"""Type variable for the scheduler class.

Used to bound the scheduler class."""


class SchedulerSpec(Generic[W]):
    r"""This class is a wrapper around the scheduler class to make it compatible with the CTFM framework.

    It holds the target scheduler class + init kwargs. Calling it with an optimizer returns a live scheduler instance.

    Args:
        scheduler_cls: The scheduler class to wrap.
        \*\*kwargs: The keyword arguments to pass to the scheduler class.
    """

    def __init__(self, scheduler_cls: Type[W], **kwargs: Any) -> None:
        r"""Inits :class:`SchedulerSpec`.

        Args:
            scheduler_cls: The scheduler class to wrap.
            \*\*kwargs: The keyword arguments to pass to the scheduler class.
        """
        self._cls = scheduler_cls
        self._kwargs = kwargs

    def __call__(self, optimizer: torch.optim.Optimizer) -> W:
        """Create a new scheduler instance with the given optimizer class.

        Args:
            optimizer: The optimizer to schedule the learning rate for.

        Returns:
            scheduler: The scheduler instance with the given optimizer.
        """
        return self._cls(optimizer=optimizer, **self._kwargs)

    def __str__(self) -> str:
        """Return string representation of the scheduler spec.

        Returns:
            A string representation of the scheduler spec.
        """
        kwargs_str = ", ".join(f"{k}={v!r}" for k, v in self._kwargs.items())
        return f"{self.__class__.__name__}({kwargs_str})"

    def __repr__(self) -> str:
        """Return string representation of the scheduler spec.

        Returns:
            A string representation of the scheduler spec.
        """
        return self.__str__()

    def get_hyperparameters(self) -> dict[str, Any]:
        """Return a dictionary representation of the scheduler spec as hyperparameters.

        Returns:
            A dictionary representation of the scheduler spec.
        """
        return self._kwargs


class WarmupMultiStepLRScheduler(SchedulerSpec[_WarmupMultiStepLRScheduler]):
    """Wrapper around the :class:`_WarmupMultiStepLRScheduler` to make it compatible with the CTFM framework.

    Args:
        lr_step_size: The step size for changing the learning rate.
        num_iterations: The number of iterations to schedule the learning rate for.
        gamma: The gamma to schedule the learning rate for. Default is ``0.1``.
        warmup_factor: The warmup factor to schedule the learning rate for. Default is ``0.001``.
        warmup_iterations: The warmup iterations to schedule the learning rate for. Default is ``1000``.
        warmup_method: The warmup method to schedule the learning rate for.
            Either :class:`LRSchedulerWarmupMethod.CONSTANT` or :class:`LRSchedulerWarmupMethod.LINEAR`.
            Default is :class:`LRSchedulerWarmupMethod.LINEAR`.
    """

    def __init__(
        self,
        lr_step_size: int,
        num_iterations: int,
        gamma: float = 0.1,
        warmup_factor: float = 0.001,
        warmup_iterations: int = 1000,
        warmup_method: LRSchedulerWarmupMethod = LRSchedulerWarmupMethod.LINEAR,
    ):
        """Inits :class:`WarmupMultiStepLRScheduler`.

        Args:
            lr_step_size: The step size for changing the learning rate.
            num_iterations: The number of iterations to schedule the learning rate for.
            gamma: The gamma to schedule the learning rate for. Default is ``0.1``.
            warmup_factor: The warmup factor to schedule the learning rate for. Default is ``0.001``.
            warmup_iterations: The warmup iterations to schedule the learning rate for. Default is ``1000``.
            warmup_method: The warmup method to schedule the learning rate for.
                Either :class:`LRSchedulerWarmupMethod.CONSTANT` or :class:`LRSchedulerWarmupMethod.LINEAR`.
                Default is :class:`LRSchedulerWarmupMethod.LINEAR`.
        """
        super().__init__(
            _WarmupMultiStepLRScheduler,
            lr_step_size=lr_step_size,
            num_iterations=num_iterations,
            gamma=gamma,
            warmup_factor=warmup_factor,
            warmup_iterations=warmup_iterations,
            warmup_method=warmup_method,
        )


class WarmupCosineLRScheduler(SchedulerSpec[_WarmupCosineLRScheduler]):
    """Wrapper around the :class:`_WarmupCosineLRScheduler` to make it compatible with the CTFM framework.

    Args:
        max_iterations: The maximum number of iterations to schedule the learning rate for.
        warmup_factor: The warmup factor to schedule the learning rate for. Default is ``0.001``.
        warmup_iterations: The warmup iterations to schedule the learning rate for. Default is ``1000``.
        warmup_method:  The warmup method to schedule the learning rate for.
            Either :class:`LRSchedulerWarmupMethod.CONSTANT` or :class:`LRSchedulerWarmupMethod.LINEAR`.
            Default is :class:`LRSchedulerWarmupMethod.LINEAR`.
    """

    def __init__(
        self,
        max_iterations: int,
        warmup_factor: float = 0.001,
        warmup_iterations: int = 1000,
        warmup_method: LRSchedulerWarmupMethod = LRSchedulerWarmupMethod.LINEAR,
        end_lr: float = 0.0,
    ):
        """Inits :class:`WarmupCosineLRScheduler`.

        Args:
            max_iterations: The maximum number of iterations to schedule the learning rate for.
            warmup_factor: The warmup factor to schedule the learning rate for. Default is ``0.001``.
            warmup_iterations: The warmup iterations to schedule the learning rate for. Default is ``1000``.
            warmup_method:  The warmup method to schedule the learning rate for.
                Either :class:`LRSchedulerWarmupMethod.CONSTANT` or :class:`LRSchedulerWarmupMethod.LINEAR`.
                Default is :class:`LRSchedulerWarmupMethod.LINEAR`.
        """
        super().__init__(
            _WarmupCosineLRScheduler,
            max_iterations=max_iterations,
            warmup_factor=warmup_factor,
            warmup_iterations=warmup_iterations,
            warmup_method=warmup_method,
            end_lr=end_lr,
        )


def _get_warmup_factor_at_iteration(
    method: LRSchedulerWarmupMethod, curr_iter: int, warmup_iterations: int, warmup_factor: float
) -> float:
    """Return the learning rate warmup factor at a specific iteration.

    Args:
        method: Warmup method. Either :class:`LRSchedulerWarmupMethod.CONSTANT` or
            :class:`LRSchedulerWarmupMethod.LINEAR`.
        curr_iter: Iteration at which to calculate the warmup factor.
        warmup_iterations: The length of the warmup phases.
        warmup_factor: The base warmup factor (the meaning changes according to the method used).

    Returns:
        The effective warmup factor at the given iteration.
    """
    if curr_iter >= warmup_iterations:
        return 1.0

    if method == LRSchedulerWarmupMethod.CONSTANT:
        return warmup_factor
    else:  # method == LRSchedulerWarmupMethod.LINEAR:
        alpha = curr_iter / warmup_iterations
        return warmup_factor * (1 - alpha) + alpha
