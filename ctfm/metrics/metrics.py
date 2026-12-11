"""Metric implementations for CTFM."""

import torch

from ctfm.metrics.auroc_metric import AUROCMetric
from ctfm.metrics.balanced_accuracy_metric import BalancedAccuracyMetric
from ctfm.metrics.base import CTFMMetric, MetricResult
from ctfm.metrics.cvpr26_binary_eval_metric import CVPR26BinaryEvalMetric
from ctfm.metrics.cvpr26_joint_eval_metric import CVPR26JointEvalMetric
from ctfm.metrics.cvpr26_leaderboard_metric import CVPR26LeaderboardMetric
from ctfm.metrics.cvpr26_per_task_eval_metric import CVPR26PerTaskEvalMetric
from ctfm.metrics.seg_dice_metric import SegDiceMetric

__all__ = [
    "AUROCMetric",
    "AccuracyMetric",
    "BalancedAccuracyMetric",
    "CVPR26BinaryEvalMetric",
    "CVPR26JointEvalMetric",
    "CVPR26LeaderboardMetric",
    "CVPR26PerTaskEvalMetric",
    "SegDiceMetric",
    "TensorMeanMetric",
    "TensorNormMetric",
]


class TensorMeanMetric(CTFMMetric):
    """Compute the mean of a tensor."""

    def compute(self, tensor: torch.Tensor) -> MetricResult:
        mean_value = tensor.float().mean()
        return MetricResult.from_components_unweighted({self.display_name: mean_value})


class TensorNormMetric(CTFMMetric):
    """Compute the p-norm of a tensor."""

    def __init__(self, p: float = 2.0, **kwargs) -> None:
        super().__init__(**kwargs)
        self.p = p

    def compute(self, tensor: torch.Tensor) -> MetricResult:
        norm_value = torch.norm(tensor.float(), p=self.p)
        return MetricResult.from_components_unweighted({self.display_name: norm_value})


class AccuracyMetric(CTFMMetric):
    """Compute the accuracy of a tensor."""

    def compute(
        self,
        targets: torch.Tensor,
        predictions: torch.Tensor | None = None,
        logits: torch.Tensor | None = None,
    ) -> MetricResult:
        if predictions is None:
            if logits is None:
                raise ValueError("Either predictions or logits must be provided.")
            predictions = logits.argmax(dim=1)

        accuracy_value = (predictions == targets).float().mean()
        return MetricResult.from_components_unweighted({self.display_name: accuracy_value})
