"""CVPR26 binary eval metric — same reduction as joint eval; optional ``group_value`` reserved for filtering."""

from __future__ import annotations

from typing import Any

from ctfm.metrics.cvpr26_joint_eval_metric import CVPR26JointEvalMetric


class CVPR26BinaryEvalMetric(CVPR26JointEvalMetric):
    """Challenge-style binary metrics; computation matches :class:`CVPR26JointEvalMetric`."""

    def __init__(self, group_value: str | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.group_value = group_value
