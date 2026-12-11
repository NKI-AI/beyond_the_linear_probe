"""Leaderboard-oriented CVPR26 metric — same joint balanced-accuracy / AUROC / average as training."""

from ctfm.metrics.cvpr26_joint_eval_metric import CVPR26JointEvalMetric


class CVPR26LeaderboardMetric(CVPR26JointEvalMetric):
    """Identical to :class:`CVPR26JointEvalMetric` (macro BalAcc, AUROC, and their mean)."""
