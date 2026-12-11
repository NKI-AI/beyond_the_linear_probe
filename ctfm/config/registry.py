"""Config-to-class registry system for CTFM framework."""

import importlib
import inspect
import logging
import traceback
from pathlib import Path
from typing import Any

from ctfm.config.base import BaseConfig
from ctfm.config.exceptions import (
    ClassInstantiationError,
    ClassNotFoundError,
    RegistryError,
    RegistryMappingError,
    RegistryNotInitializedError,
)

logger = logging.getLogger(__name__)

_CONFIG_REGISTRY: dict[str, Any] = {}
"""Dictionary mapping config import paths to their implementation classes."""
_DISCOVERY_DONE = False
"""Flag indicating whether the registry has been discovered."""
_REGISTRY_INITIALIZED = False
"""Flag indicating whether the registry has been initialized."""


def register_config(cls: type[BaseConfig]) -> type[BaseConfig]:
    """Decorator to register a config class.

    Args:
        cls: The class to register.

    Returns:
        The class to register.

    """
    class_name = cls.__name__
    if class_name.endswith("Config"):
        base_name = class_name.replace("Config", "")
        registry_key = f"{cls.__module__}.{class_name}"
        _CONFIG_REGISTRY[registry_key] = base_name

        # Do not set _DISCOVERY_DONE or _REGISTRY_INITIALIZED here
        # Discovery must be explicitly triggered via initialize_registry()

    return cls


def _discover_and_register_configs() -> None:
    """Discover and resolve config-to-class mappings."""
    global _DISCOVERY_DONE
    ctfm_root = Path(__file__).parent.parent

    for config_file in ctfm_root.rglob("*_config.py"):
        if config_file.name == "__init__.py":
            continue

        module_name = str(config_file.relative_to(ctfm_root.parent).with_suffix("")).replace("/", ".")

        try:
            logger.info(f"Importing config module: {module_name}")
            config_module = importlib.import_module(module_name)

            decorated_classes = {
                name: obj
                for name, obj in inspect.getmembers(config_module, inspect.isclass)
                if (
                    hasattr(obj, "__module__")
                    and obj.__module__ == module_name
                    and f"{module_name}.{name}" in _CONFIG_REGISTRY
                )
            }

            if not decorated_classes:
                continue

            impl_module_name = (
                module_name[:-7] if module_name.endswith("_config") else ".".join(module_name.split(".")[:-1])
            )
            impl_module = importlib.import_module(impl_module_name)

            for full_config_path, impl_class_name in _CONFIG_REGISTRY.items():
                if not isinstance(impl_class_name, str):
                    continue  # Already resolved

                config_module_path, _ = full_config_path.rsplit(".", 1)
                if config_module_path != module_name:
                    continue

                if not hasattr(impl_module, impl_class_name):
                    raise RegistryMappingError(
                        full_config_path,
                        impl_class_name,
                        f"Implementation class '{impl_class_name}' not found in '{impl_module_name}'.",
                    )

                _CONFIG_REGISTRY[full_config_path] = getattr(impl_module, impl_class_name)

        except ImportError as e:
            logger.warning(f"Failed to import {module_name}: {e}. Full traceback:\n{traceback.format_exc()}. Skipping.")
        except Exception as e:
            logger.error(f"Error processing {module_name}: {e}")
            # Re-raise with full traceback information
            raise Exception(f"{e}\n\nFull traceback:\n{traceback.format_exc()}") from e

    _DISCOVERY_DONE = True


def get_registered_configs() -> dict[str, Any]:
    """Return the registered config -> implementation class mappings.

    Raises:
        RegistryNotInitializedError: If :func:`initialize_registry()` was never called.

    """
    if not _REGISTRY_INITIALIZED:
        raise RegistryNotInitializedError()
    return _CONFIG_REGISTRY.copy()


def get_class_for_config(config_path: str) -> Any:
    """Return the class implementing the given config path.

    Args:
        config_path: The import path of the config.

    Returns:
        The class implementing the given config path.

    Raises:
        RegistryNotInitializedError: If :func:`initialize_registry()` was never called.
        ClassNotFoundError: If the config is not registered.
        RegistryMappingError: If the mapping was never resolved to a class.

    """
    if not _REGISTRY_INITIALIZED:
        raise RegistryNotInitializedError()

    if config_path not in _CONFIG_REGISTRY:
        raise ClassNotFoundError(config_path, f"Not found in registry. Available: {list(_CONFIG_REGISTRY.keys())}")

    impl = _CONFIG_REGISTRY[config_path]
    if isinstance(impl, str):
        raise RegistryMappingError(
            config_path,
            impl,
            f"Registry entry was not resolved to a class. In registry '{config_path}' it points to '{impl}', "
            f"but '{impl}' is not a class, it is a string. This is probably because the class is not decorated "
            f"with @register_config or something else went wrong.",
        )

    if not callable(impl):
        raise ClassInstantiationError(
            impl,
            f"Registry entry resolved to '{impl}', but it is not callable. "
            f"Make sure that the class is decorated with @register_config and that the class is callable.",
        )
    return impl


def validate_registry() -> list[str]:
    """Validate all resolved mappings.

    Returns:
        A list of errors found in the registry.

    Raises:
        RegistryNotInitializedError: If :func:`initialize_registry()` was never called.

    """
    if not _REGISTRY_INITIALIZED:
        raise RegistryNotInitializedError()

    errors = []
    for config_path, impl_class in _CONFIG_REGISTRY.items():
        if isinstance(impl_class, str):
            errors.append(
                f"Unresolved mapping for '{config_path}'. "
                f"This probably means that something went wrong with the registry discovery. "
            )
        elif not callable(impl_class):
            errors.append(
                f"Mapped object for '{config_path}' is not callable: {impl_class}"
                f"This means that the registry is resolved to an object that is not a class. "
            )
    return errors


def initialize_registry(force: bool = False) -> None:
    """Initialize the registry once.

    Args:
        force: If ``True``, the registry will be re-initialized even if it has already been initialized.
            Default is ``False``.

    Raises:
        RegistryError: If the registry validation fails.

    """
    global _DISCOVERY_DONE, _REGISTRY_INITIALIZED
    if _REGISTRY_INITIALIZED and not force:
        return
    _discover_and_register_configs()
    _REGISTRY_INITIALIZED = True
    errors = validate_registry()
    if errors:
        error_str = "\n".join(errors)
        raise RegistryError(f"Registry validation failed with errors: {error_str}")
