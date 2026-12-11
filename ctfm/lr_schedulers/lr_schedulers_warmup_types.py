"""This module contains the warmup methods for the LR schedulers for the CTFM framework."""

from ctfm.type_aliases import CTFMEnum


class LRSchedulerWarmupMethod(CTFMEnum):
    """Warmup method for the LR scheduler."""

    LINEAR = "linear"
    CONSTANT = "constant"
