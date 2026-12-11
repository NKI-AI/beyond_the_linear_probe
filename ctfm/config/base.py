"""BaseConfig for the CTFM framework."""

from typing import Any, Self, Type, TypeVar

from pydantic import BaseModel, Field, model_validator

# Generic type variable for subclasses of BaseConfig
T = TypeVar("T", bound="BaseConfig")


class BaseConfig(BaseModel):
    """Base class for all `CTFM` configuration models.

    Subclasses should override :meth:`validate` to enforce domain-specific constraints.

    """

    import_path: str = Field(
        default="",
        description="Import path of this config's class",
    )
    """The import path of this config's class. Set automatically by the framework."""

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        cls.import_path = f"{cls.__module__}.{cls.__name__}"

    @model_validator(mode="after")
    def _run_extra_validation(self) -> Self:
        """Called after Pydantic's validation pipeline. Executes the subclass :meth:`validate` hook."""
        try:
            self.extra_validate()
        except Exception as e:
            # Re-raise with class context for better error messages
            raise ValueError(f"{self.__class__.__name__} validation failed: {e}") from e
        return self

    def extra_validate(self) -> None:
        """Hook for subclasses to perform custom validation.

        Raises:
            ValueError: If any constraint is violated.

        """
        # Default is no additional checks
        return None

    @classmethod
    def from_dict(cls: Type[T], config_dict: dict[str, Any]) -> T:
        """Instantiate a config object from a raw dictionary.

        Uses Pydantic v2's :meth:`model_validate` under the hood to parse and validate input data.

        Args:
            config_dict: The dictionary to instantiate the config from.

        Returns:
            The instantiated config.

        Raises:
            ValidationError: If the dictionary is invalid.

        """
        return cls.model_validate(config_dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert a config object to a dictionary.

        Returns:
            Dictionary representation of the config.
        """
        return self.model_dump()

    def to_filtered_dict(self, keys_to_exclude: list[str] = ["import_path"]) -> dict[str, Any]:
        """Recursively convert the config to a dict, excluding specified keys at all levels.

        Args:
            keys_to_exclude: Keys to remove recursively from the dict. Default is ``["import_path"]``.

        Returns:
            The filtered dictionary.

        """

        if len(keys_to_exclude) == 0:
            return self.to_dict()

        def _filter(obj: Any) -> Any:
            if isinstance(obj, BaseModel):
                return {
                    k: _filter(v)
                    for k, v in obj.model_dump().items()
                    if not keys_to_exclude or k not in keys_to_exclude
                }
            elif isinstance(obj, dict):
                return {k: _filter(v) for k, v in obj.items() if not keys_to_exclude or k not in keys_to_exclude}
            elif isinstance(obj, list):
                return [_filter(item) for item in obj]
            else:
                return obj

        return _filter(self)

    def __str__(self) -> str:
        """Return a string representation of the config.

        Returns:
            A string representation of the config.

        """
        string = f"{self.__class__.__name__}(\n"
        for k, v in self.to_dict().items():
            if isinstance(v, BaseModel):
                string += f"  {k}={v.__str__()},\n"
            elif isinstance(v, list):
                string += f"  {k}=[\n"
                for item in v:
                    string += f"    {item.__str__()},\n"
                string += f"  ],\n"
            elif isinstance(v, dict):
                string += f"  {k}={{\n"
                for k, v in v.items():
                    string += f"    {k}={v},\n"
                string += f"  }},\n"
            else:
                string += f"  {k}={v},\n"
        string = string.rstrip(",\n")
        string += ")"
        string = string.replace("\n)", ")")
        return string

    def __repr__(self) -> str:
        """Return a string representation of the config.

        This is the same as :meth:`__str__`.

        Returns:
            A string representation of the config.

        """
        return self.__str__()

    def __eq__(self, other: Any) -> bool:
        """Check if two configs are equal.

        Args:
            other: A config to compare to.

        Returns:
            True if the configs are equal, False otherwise.

        """
        return self.to_dict() == other.to_dict()
