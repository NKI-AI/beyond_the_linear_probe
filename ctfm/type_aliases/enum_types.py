"""Enum types for CTFM framework."""

from enum import StrEnum
from typing import Any

__all__ = ["CTFMEnum", "Dimensionality"]


class CTFMEnum(StrEnum):
    """Base enum class for FOMO framework with case-insensitive matching."""

    @classmethod
    def _missing_(cls, value: object) -> Any:
        """Handle case-insensitive matching for string values.

        Args:
            value: The value to match.

        Returns:
            The enum member if found, otherwise raises a ValueError.

        Raises:
            ValueError: If the value is not a valid enum member.
        """
        if isinstance(value, str):
            value = value.lower()
            for member in cls:
                if member.value == value:
                    return member
        raise ValueError(f"{value!r} is not a valid {cls.__name__}")

    @classmethod
    def values(cls) -> list[str]:
        """Get all enum values as a list.

        Returns:
            A list of all enum values.
        """
        return [member.value for member in cls]

    @classmethod
    def names(cls) -> list[str]:
        """Get all enum names as a list.

        Returns:
            A list of all enum names.
        """
        return [member.name for member in cls]

    def __str__(self) -> str:
        """String representation returns the value.

        Returns:
            The string representation of the enum value.
        """
        return self.value

    def __repr__(self) -> str:
        """Detailed string representation.

        Returns:
            The detailed string representation of the enum value.
        """
        return f"{self.__class__.__name__}.{self.name}({self.value!r})"


class Dimensionality(CTFMEnum):
    ONE_D = "1d"
    TWO_D = "2d"
    THREE_D = "3d"

    def __int__(self) -> int:
        """Get the value of the dimension.

        Returns:
            The integer value of the dimensionality.
        """
        match self:
            case Dimensionality.ONE_D:
                return 1
            case Dimensionality.TWO_D:
                return 2
            case Dimensionality.THREE_D:
                return 3
