"""Importer utilities for the CTFM framework."""

import importlib
from typing import Any

from ctfm.type_aliases import PathLikeStr


def str_to_class(class_path: PathLikeStr) -> Any:
    """Convert a string to a class.

    Args:
        class_path: The path to the class.

    Returns:
        The class object.

    Examples:
        >>> from ctfm.utils import str_to_class
        >>> str_to_class("ctfm.optimizers.optimizers_config.AdamConfig")
        <class 'ctfm.optimizers.optimizers_config.AdamConfig'>
    """
    class_path = str(class_path).strip()
    module_name, class_name = class_path.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, class_name)
