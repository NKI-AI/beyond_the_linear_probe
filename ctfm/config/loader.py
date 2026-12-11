"""This module contains the loader for the config.

It is used to load the config from a yaml file and instantiate the classes.

"""

import logging
import traceback
from typing import Any

from ctfm.config.base import BaseConfig
from ctfm.config.exceptions import ClassInstantiationError, ImportPathError
from ctfm.config.registry import get_class_for_config

logger = logging.getLogger(f"{__name__}")


def build_from_config(obj: Any, recursive: bool = True, **kwargs: dict[str, Any]) -> Any:
    """Recursively instantiate any BaseConfig or nested structure of :class:`~ctfm.config.base.BaseConfig` objects.

    If `recursive=True`, all nested subconfigs with an :attr:`~ctfm.config.base.BaseConfig.import_path` are
    recursively instantiated. Otherwise, they are converted to :obj:`dict` objects.

    Args:
        obj: The object to build from the config.
        recursive: If True, recursively instantiate all nested :class:`~ctfm.config.base.BaseConfig` objects
            with :attr:`~ctfm.config.base.BaseConfig.import_path`. If ``False``, only the top-level config is
            instantiated; subconfigs are passed as plain :obj:`dict` objects. Default is `True`.
        kwargs: Additional keyword arguments to pass to the class constructor for the top-level config if obj is
            a :class:`~ctfm.config.base.BaseConfig`. If ``obj`` is a list or dict, these kwargs are passed to the
            class constructor for each element.

    Returns:
        The instantiated object (class instance).
    """

    if isinstance(obj, BaseConfig):
        if getattr(obj, "import_path", None):
            return instantiate_class_from_config(obj, recursive=recursive, **kwargs)
        else:
            return obj
    # Recursively instantiate lists
    elif isinstance(obj, list):
        return [build_from_config(x, recursive=recursive, **kwargs) for x in obj]
    # Recursively instantiate dicts
    elif isinstance(obj, dict):
        return {k: build_from_config(v, recursive=recursive, **kwargs) for k, v in obj.items()}
    # Return primitive or already-instantiated
    else:
        return obj  # primitive or already-instantiated


def instantiate_class_from_config(
    cfg: BaseConfig,
    recursive: bool = True,
    **kwargs: dict[str, Any],
) -> Any:
    """Instantiate a :class:`~ctfm.config.base.BaseConfig` object into its actual class.

    Recursively instantiates subconfigs if `recursive=True`. Supports nested :obj:`dict` / :obj:`list` objects
    of configs, unions, etc.

    Args:
        cfg: The config object to instantiate.
        recursive
            If True, recursively instantiate all nested :class:`~ctfm.config.base.BaseConfig` objects with
            :attr:`~ctfm.config.base.BaseConfig.import_path`. If ``False``, only the top-level config is
            instantiated; subconfigs are passed as plain :obj:`dict` objects. Default is ``True``.
        kwargs: Additional keyword arguments to pass to the class constructor for the top-level config.

    Returns:
        The instantiated object (class instance).

    """
    if not isinstance(cfg, BaseConfig):
        raise ValueError(f"Expected BaseConfig, got {type(cfg)}")

    import_path = getattr(cfg, "import_path", None)
    if not import_path:
        raise ImportPathError("None", f"No import_path specified for config {cfg.__class__.__name__}")

    cls = get_class_for_config(import_path)
    if not callable(cls):
        raise ClassInstantiationError(import_path, f"{cls} is not callable")

    # Recursively process fields
    kwargs_for_instantiation = {}
    for key, value in cfg:
        if key in {"import_path", "name"}:
            continue

        if recursive:
            kwargs_for_instantiation[key] = _recursively_instantiate_value(value, recursive=True)
        else:
            # Turn subconfigs into dicts only one level deep
            kwargs_for_instantiation[key] = _recursively_to_dict(value)

    for key, value in kwargs.items():
        if key in kwargs_for_instantiation:
            logger.warning(
                f"Key {key} already exists in cfg {cfg.__class__.__name__}, replacing with value from kwargs"
            )
        kwargs_for_instantiation[key] = value

    try:
        return cls(**kwargs_for_instantiation)
    except Exception as e:
        raise ClassInstantiationError(
            import_path, f"Failed to instantiate {cls.__name__}: {e}" f"\n\nFull traceback:\n{traceback.format_exc()}"
        ) from e


def _recursively_instantiate_value(obj: Any, recursive: bool) -> Any:
    """Recursively instantiate an object.

    If it is a :class:`~ctfm.config.base.BaseConfig`, it is instantiated if it
    has an :attr:`~ctfm.config.base.BaseConfig.import_path`.
    If it is a :obj:`list` or :obj:`dict` of :class:`~ctfm.config.base.BaseConfig` objects, it is
    recursively instantiated. If it is a primitive, it is returned as is.

    Args:
        obj: The object to recursively instantiate.
        recursive: If ``True``, recursively instantiate all nested :class:`~ctfm.config.base.BaseConfig` objects with
            :attr:`~ctfm.config.base.BaseConfig.import_path`. If ``False``, only the top-level
            config is instantiated; subconfigs are passed as plain :obj:`dict` objects. Default is ``True``.

    Returns:
        The instantiated object (class instance).

    """
    if isinstance(obj, BaseConfig):
        if getattr(obj, "import_path", None):
            return instantiate_class_from_config(obj, recursive=recursive)
        else:
            return obj
    elif isinstance(obj, list):
        return [_recursively_instantiate_value(v, recursive) for v in obj]
    elif isinstance(obj, dict):
        return {k: _recursively_instantiate_value(v, recursive) for k, v in obj.items()}
    else:
        return obj


def _recursively_to_dict(obj: Any) -> Any:
    """Recursively convert an object to a :obj:`dict`, if it is a :class:`~ctfm.config.base.BaseConfig`,
    or a :obj:`list` or :obj:`dict` of :class:`~ctfm.config.base.BaseConfig` objects.

    Args:
        obj: The object to recursively convert to a dict. If it is a :class:`~ctfm.config.base.BaseConfig`,
            it is converted to a :obj:`dict`. If it is a :obj:`list` or :obj:`dict` of
            :class:`~ctfm.config.base.BaseConfig` objects, or dict of :class:`~ctfm.config.base.BaseConfig`
            objects, it is converted to a :obj:`list` or :obj:`dict` of :obj:`dict` objects.
            If it is a primitive, it is returned as is.

    Returns:
        The converted :obj:`dict` object.

    """
    if isinstance(obj, BaseConfig):
        return obj.model_dump()
    elif isinstance(obj, list):
        return [_recursively_to_dict(v) for v in obj]
    elif isinstance(obj, dict):
        return {k: _recursively_to_dict(v) for k, v in obj.items()}
    else:
        return obj
