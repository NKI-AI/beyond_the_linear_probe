"""MinMax enum."""

from ctfm.type_aliases import CTFMEnum


class MinMax(CTFMEnum):
    """Direction for choosing a 'better' scalar value."""

    MIN = "min"
    MAX = "max"
