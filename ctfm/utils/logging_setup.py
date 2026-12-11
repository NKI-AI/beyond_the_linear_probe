"""Logging utilities for the CTFM framework."""

import logging

from ctfm.type_aliases import PathLikeStr


# Custom formatter to align the name of the logger
class AlignedFormatter(logging.Formatter):
    """Custom formatter to align the name of the logger.

    Args:
        fmt: The format string to use.
        datefmt: The date format string to use.
        style: The style to use. For example, `%` for string formatting.
        name_width: The width of the name.

    Example:
        >>> formatter = AlignedFormatter("[%(asctime)s][%(name)s][%(levelname)s] - %(message)s", name_width=10)
        >>> logger.addHandler(logging.StreamHandler())
        >>> logger.setFormatter(formatter)
        >>> logger.info("Hello, world!")
        [2025-01-01 12:00:00][test      ][INFO] - Hello, world!
    """

    def __init__(self, fmt=None, datefmt=None, style="%", name_width=40) -> None:
        """Inits :class:`AlignedFormatter`.

        Args:
            fmt: The format string to use.
            datefmt: The date format string to use.
            style: The style to use. For example, `%` for string formatting.
            name_width: The width of the name.
        """
        super().__init__(fmt=fmt, datefmt=datefmt, style=style)
        self.name_width = name_width

    def format(self, record: logging.LogRecord) -> str:
        """Format the log record with aligned name.

        Args:
            record: The log record to format.
        """
        original_name = record.name
        record.name = original_name.ljust(self.name_width)
        formatted = super().format(record)
        record.name = original_name  # reset in case other formatters use it
        return formatted


# Custom formatter to frame the name of the logger
class FramedNameFormatter(logging.Formatter):
    """Custom formatter to frame the name of the logger.

    Args:
            fmt: The format string to use.
            datefmt: The date format string to use.
            style: The style to use. For example, `%` for string formatting.
            name_width: The width of the name.
            fillchar: The character to use to frame the name. Must be a single character.

    Example:
        >>> formatter = FramedNameFormatter(
        ...     "[%(asctime)s][%(name)s][%(levelname)s] - %(message)s",
        ...     name_width=16,
        ...     fillchar='·'
        ... )
        >>> logger.addHandler(logging.StreamHandler())
        >>> logger.setFormatter(formatter)
        >>> logger.info("Hello, world!")
        [2025-01-01 12:00:00][......test......][INFO] - Hello, world!
    """

    def __init__(self, fmt=None, datefmt=None, style="%", name_width=40, fillchar="-") -> None:
        """Init :class:`FramedNameFormatter`.

        Args:
            fmt: The format string to use.
            datefmt: The date format string to use.
            style: The style to use. For example, `%` for string formatting.
            name_width: The width of the name.
            fillchar: The character to use to frame the name. Must be a single character.
        """
        super().__init__(fmt=fmt, datefmt=datefmt, style=style)
        self.name_width = name_width
        if len(fillchar) != 1:
            raise ValueError("fillchar must be a single character")
        self.fillchar = fillchar

    def format(self, record: logging.LogRecord) -> str:
        """Format the log record.

        Args:
            record: The log record to format.

        Returns:
            The formatted log record.
        """
        original_name = record.name
        # Add space around the name, then center with fillchar
        spaced_name = f" {original_name} "
        record.name = spaced_name.center(self.name_width, self.fillchar)
        formatted = super().format(record)
        record.name = original_name
        return formatted


def setup_logging(
    level: int | str = logging.INFO, filename: PathLikeStr | None = None, is_main_rank: bool = True
) -> None:
    """Configure the root logger for the entire application.

    Args:
        level: The logging level to set. If an integer, it should be one of these numbers
            (``50``, ``40``, ``30``, ``20``, ``10``, ``0``). If a string, it should be one of the predefined level
            names (``CRITICAL``, ``ERROR``, ``WARNING``, ``INFO``, ``DEBUG``, ``NOTSET``). The mapping is as follows:

                - ``CRITICAL``: ``50``
                - ``ERROR``: ``40``
                - ``WARNING``: ``30``
                - ``INFO``: ``20``
                - ``DEBUG``: ``10``
                - ``NOTSET``: ``0``

            If a higher level is set, the lower levels will be suppressed. For example, if ``INFO`` is set,
            ``DEBUG`` will not be printed. Default is :class:`logging.INFO` (20).
        filename: Path to the log file. If provided, logs will be written to this file.
            Default is :obj:`None` (no file logging).
        is_main_rank: Whether this is the main rank (rank 0). If ``True``, logs will be printed to console.
                If ``False``, logs will only be written to file (if filename is provided).
                Default is ``True``.
    """
    root_logger = logging.getLogger()  # the root logger
    root_logger.setLevel(level)

    # Only add console handler for main rank
    if is_main_rank:
        handler = logging.StreamHandler()
        handler.setLevel(level)

        # set torch and lightning logs to WARNING
        for name in logging.root.manager.loggerDict:
            if name.startswith("torch") or name.startswith("lightning"):
                logging.getLogger(name).setLevel("WARNING")

        formatter = FramedNameFormatter(
            "[%(asctime)s][%(name)s][%(levelname)s] - %(message)s", name_width=46, fillchar="·"
        )
        handler.setFormatter(formatter)

        # Avoid adding multiple handlers if configure_logging is called twice
        if not root_logger.handlers:
            root_logger.addHandler(handler)

    # Add a file handler if a filename is provided. This is useful for saving logs to a file.
    if filename is not None:
        file_handler = logging.FileHandler(filename)
        file_handler.setLevel(level)

        # Use the same formatter for file handler
        formatter = FramedNameFormatter(
            "[%(asctime)s][%(name)s][%(levelname)s] - %(message)s", name_width=46, fillchar="·"
        )
        file_handler.setFormatter(formatter)

        root_logger.addHandler(file_handler)

    # Only show warning on main rank
    if is_main_rank:
        logging.warning("CTFM is not intended for clinical use. Use at your own risk.")
