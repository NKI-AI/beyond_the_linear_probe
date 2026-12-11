from ctfm.type_aliases.enum_types import CTFMEnum


class Reduction(CTFMEnum):
    """Reduction type."""

    MEAN = "mean"
    SUM = "sum"
    NONE = "none"
