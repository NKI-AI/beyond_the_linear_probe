"""Warn once utility."""

import logging
import warnings
from typing import Set

_warned_messages: Set[str] = set()


def warn_once(msg: str, logger: logging.Logger | None = None) -> None:
    """Log a warning message only once per process run.

    Args:
        msg: The warning message to log.
        logger: Logger to emit the warning to. Default is :obj:`None`.
    """
    global _warned_messages
    if msg not in _warned_messages:
        logger.warning(msg) if logger else warnings.warn(msg)
        _warned_messages.add(msg)
