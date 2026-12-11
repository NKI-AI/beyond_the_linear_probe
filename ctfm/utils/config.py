"""Config utilities for the CTFM framework."""

import logging
from typing import TypeVar

T = TypeVar("T")


def resolve_setting(
    explicit: T | None,
    config_value: T | None,
    default: T,
    name: str,
    logger: logging.Logger | None = None,
) -> T:
    """Resolve a setting from explicit argument, config, or fallback.

    Order of precedence:

    1. explicit   — what the caller passed into :meth:`__init__` of arbitrary type :class:`T`
    2. config     — what's defined in cfg.trainer of arbitrary type :class:`T`
    3. default    — the hardcoded fallback, with a warning, of arbitrary type :class:`T`

    Args:
        explicit: Value passed in by the caller (could be :obj:`None`).
        config_value: Value from your config object (could be :obj:`None`).
        default: Fallback value to use if both above are :obj:`None`.
        name: Human‑readable setting name for logging.
        logger: Logger to use for logging. Default is :obj:`None`.

    Returns:
        The resolved setting of type :class:`T`.
    """
    if explicit is not None:
        return explicit
    if config_value is not None:
        return config_value

    if logger:
        logger.warning(f"No {name} specified in config or init; defaulting to {default!r}.")
    return default
