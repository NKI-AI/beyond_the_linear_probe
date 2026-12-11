"""Settings for config loading in CTFM framework."""

import logging
from pathlib import Path
from typing import Type

from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException
from pydantic import ValidationError

from ctfm.config.base import T  # T is a generic type for the pydantic model
from ctfm.config.exceptions import ConfigFileError
from ctfm.type_aliases import PathLikeStr

logger = logging.getLogger(__name__)


__all__ = ["dict_to_yaml_str", "load_yaml_config_from_path", "read_yaml_file", "validate_config_dict"]


def dict_to_yaml_str(data: dict) -> str:
    """Convert a dictionary to a YAML-like string.

    Args:
        data: The dictionary to convert to a YAML-like string.

    Returns:
        The YAML-like string.

    """
    return OmegaConf.to_yaml(data, resolve=True)


def read_yaml_file(file_path: PathLikeStr, encoding: str = "utf-8") -> dict:
    """Read a YAML file and return its contents.

    Args:
        file_path: Path to the YAML configuration file.
        encoding: File encoding to use when reading the file. Default is ``"utf-8"``.

    Returns:
        The contents of the YAML file as a dictionary.

    """
    path = Path(file_path)

    # 1) Check existence
    if not path.is_file():
        msg = f"Configuration file not found: {path!r}"
        logger.error(msg)
        raise ConfigFileError(msg)

    # 2) Read file contents
    try:
        raw = path.read_text(encoding=encoding)
    except Exception as e:
        msg = f"Failed to read config file {path!r}: {e}"
        logger.exception(msg)
        raise ConfigFileError(msg) from e

    # 3) Parse YAML with OmegaConf
    try:
        conf = OmegaConf.create(raw)
        data = OmegaConf.to_container(conf, resolve=True)
        # Ensure we return a dict
        if not isinstance(data, dict):
            msg = f"Configuration file must contain a dictionary, got {type(data).__name__}"
            logger.error(msg)
            raise ConfigFileError(msg)
    except OmegaConfBaseException as e:
        msg = f"YAML parsing error in {path!r}: {e}"
        logger.exception(msg)
        raise ConfigFileError(msg) from e

    return data


def validate_config_dict(data: dict, model: Type[T]) -> T:
    """Load a dictionary and validate against a Pydantic model.

    Args:
        data: Dictionary containing the YAML configuration data.
        model: A Pydantic BaseModel subclass to validate the parsed data against.

    Returns:
        An instance of :class:`~pydantic.BaseModel` (here :class:`~ctfm.config.base.BaseConfig`)
            populated with the parsed and validated data.

    Raises:
        ConfigFileError: If the file cannot be found, read, parsed, or validated.

    """

    # Validate with Pydantic v2
    try:
        return model.model_validate(data)
    except ValidationError as e:
        msg = f"Configuration validation failed for {model.__name__}: {e}"
        logger.exception(msg)
        raise ConfigFileError(msg) from e


def load_yaml_config_from_path(path: PathLikeStr, model: Type[T], encoding: str = "utf-8") -> T:
    """Load a YAML configuration file from a path and return a Pydantic model instance.

    Args:
        path: Path to the YAML configuration file.
        model: A Pydantic BaseModel subclass to validate the parsed data against.
        encoding: File encoding to use when reading the file. Default is ``"utf-8"``.

    Returns:
        An instance of :class:`~pydantic.BaseModel` (here :class:`~ctfm.config.base.BaseConfig`)
            populated with the parsed and validated data.

    """
    data = read_yaml_file(path, encoding=encoding)
    return validate_config_dict(data, model)
