"""Type aliases module for the CTFM framework."""

from ctfm.type_aliases.dict import AnyDict, TensorDict, TensorOrAnyDict
from ctfm.type_aliases.enum_types import CTFMEnum, Dimensionality
from ctfm.type_aliases.minmax import MinMax
from ctfm.type_aliases.path_types import PathLikeStr
from ctfm.type_aliases.reduction import Reduction
from ctfm.type_aliases.tensor import TensorOrNone

__all__ = [
    "CTFMEnum",
    "AnyDict",
    "Dimensionality",
    "MinMax",
    "PathLikeStr",
    "Reduction",
    "TensorDict",
    "TensorOrAnyDict",
    "TensorOrNone",
]
