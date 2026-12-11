"""Path types for the CTFM framework."""

import os
from pathlib import Path
from typing import Union

PathLikeStr = Union[str, Path, os.PathLike]
"""Path-like string."""
