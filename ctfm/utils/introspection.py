"""Introspection utilities for the CTFM framework."""

import inspect
from typing import Type


def own_init_params(cls: Type) -> dict[str, str]:
    """
    Return only the __init__ parameters introduced by `cls`,
    excluding those inherited from base classes.

    Values are returned as strings.
    """
    sig = inspect.signature(cls.__init__)
    own_params = dict(sig.parameters)

    for base in cls.__mro__[1:]:
        if "__init__" not in base.__dict__:
            continue
        base_sig = inspect.signature(base.__init__)
        for name in base_sig.parameters:
            own_params.pop(name, None)

    own_params.pop("self", None)

    return {name: "" if p.default is inspect._empty else repr(p.default) for name, p in own_params.items()}
