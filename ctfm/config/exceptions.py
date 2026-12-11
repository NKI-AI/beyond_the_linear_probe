"""Exceptions for the config module of CTFM framework."""


class ConfigFileError(Exception):
    """Exception raised for all errors related to reading or validating configuration files."""

    pass


class RegistryError(Exception):
    """Base exception for registry-related errors."""

    pass


class ClassNotFoundError(RegistryError):
    """Exception raised when a class cannot be found in the registry or via import.

    Args:
        class_name: The name of the class that was not found.
        context: The context in which the class was not found.

    This typically occurs when:

    1. A config class is registered but the corresponding implementation class is missing
    2. An import_path points to a non-existent class
    3. A module cannot be imported

    """

    def __init__(self, class_name: str, context: str = "") -> None:
        """Inits :class:`ClassNotFoundError`.

        Args:
            class_name: The name of the class that was not found.
            context: The context in which the class was not found.

        """
        self.class_name = class_name
        self.context = context
        message = f"Class '{class_name}' not found"
        if context:
            message += f" in {context}"
        super().__init__(message)


class ImportPathError(RegistryError):
    """Exception raised when an import path is invalid or malformed.

    Args:
        import_path: The import path that was invalid.
        reason: The reason why the import path was invalid.

    This occurs when:

    1. The import path doesn't follow the expected format ``module.path.ClassName``
    2. The module path cannot be resolved
    3. The import path is empty (``""``) or :obj:`None` when required

    """

    def __init__(self, import_path: str, reason: str = "") -> None:
        """Inits :class:`ImportPathError`.

        Args:
            import_path: The import path that was invalid.
            reason: The reason why the import path was invalid.

        """
        self.import_path = import_path
        self.reason = reason
        message = f"Invalid import path '{import_path}'"
        if reason:
            message += f": {reason}"
        super().__init__(message)


class RegistryMappingError(RegistryError):
    """Exception raised when there are issues with registry mappings.

    Args:
        config_class: The config class that was not found. target_class: The target class that was not found.
        reason: The reason why the registry mapping failed.

    This occurs when:

    1. A config class is decorated but no corresponding implementation class exists
    2. Registry discovery fails to find expected classes
    3. Circular or conflicting mappings are detected
    """

    def __init__(self, config_class: str, target_class: str, reason: str = "") -> None:
        """Inits :class:`RegistryMappingError`.

        Args:
            config_class: The config class that was not found. target_class: The target class that was not found.
            reason: The reason why the registry mapping failed.

        """
        self.config_class = config_class
        self.target_class = target_class
        self.reason = reason
        message = f"Registry mapping failed for config '{config_class}' -> '{target_class}'"
        if reason:
            message += f": {reason} "
        message += f"Make sure that '{target_class}' is a valid class."
        super().__init__(message)


class ClassInstantiationError(RegistryError):
    """Exception raised when a class cannot be instantiated.

    Args:
        class_name: The name of the class that was not instantiated.
        reason: The reason why the class was not instantiated.

    This occurs when:
        1. The resolved class is not callable
        2. Required parameters are missing
        3. The class constructor raises an exception

    """

    def __init__(self, class_name: str, reason: str = "") -> None:
        """Inits :class:`ClassInstantiationError`.

        Args:
            class_name: The name of the class that was not instantiated.
            reason: The reason why the class was not instantiated.

        """
        self.class_name = class_name
        self.reason = reason
        message = f"Failed to instantiate class '{class_name}'"
        if reason:
            message += f": {reason}"
        super().__init__(message)


class RegistryNotInitializedError(RuntimeError):
    """Raised when accessing the config registry before initialization."""

    def __init__(self) -> None:
        super().__init__(
            "Registry has not been initialized. Call `initialize_registry()` before accessing registered configs."
        )
