"""Per-dataset inverse-frequency weights with optional group multipliers."""

from __future__ import annotations

from typing import Sequence

__all__ = ["compute_inverse_frequency_weights"]


def compute_inverse_frequency_weights(
    lengths: Sequence[int],
    dataset_groups: Sequence[str] | None = None,
    group_multipliers: dict[str, float] | None = None,
) -> tuple[list[float], dict[str, object]]:
    """Compute normalised sampling weights ∝ 1 / dataset_length, with optional group boost.

    Each dataset ``i`` receives the raw weight::

        w_i = group_multipliers.get(group_i, 1.0) / max(lengths[i], 1)

    Then weights are normalised to sum to 1. Datasets with ``length == 0`` get a 0 weight.

    Args:
        lengths: Per-dataset sample counts (one int per concatenated dataset).
        dataset_groups: Optional per-dataset group tag (e.g. ``"amos"`` / ``"covid_ct"`` /
            ``"luna25"``). If :obj:`None`, no group multiplier is applied.
        group_multipliers: Optional mapping of group tag → multiplicative scalar applied
            on top of inverse frequency.

    Returns:
        Tuple ``(weights, info)`` where ``weights`` sums to 1 (or is all-zeros if every
        dataset is empty), and ``info`` is a dict with the per-step intermediates that
        callers can log for sanity checking.
    """
    n = len(lengths)
    if n == 0:
        return [], {"raw": [], "groups": [], "multipliers": []}

    if dataset_groups is not None and len(dataset_groups) != n:
        raise ValueError(f"dataset_groups length ({len(dataset_groups)}) must match number of datasets ({n}).")
    multipliers = group_multipliers or {}

    raw: list[float] = []
    used_groups: list[str | None] = []
    used_multipliers: list[float] = []
    for idx, length in enumerate(lengths):
        if length <= 0:
            raw.append(0.0)
            used_groups.append(dataset_groups[idx] if dataset_groups is not None else None)
            used_multipliers.append(0.0)
            continue
        group = dataset_groups[idx] if dataset_groups is not None else None
        mult = float(multipliers.get(group, 1.0)) if group is not None else 1.0
        raw.append(mult / float(length))
        used_groups.append(group)
        used_multipliers.append(mult)

    total = sum(raw)
    if total <= 0:
        weights = [0.0] * n
    else:
        weights = [w / total for w in raw]

    return weights, {
        "raw": raw,
        "groups": used_groups,
        "multipliers": used_multipliers,
        "lengths": list(lengths),
    }
