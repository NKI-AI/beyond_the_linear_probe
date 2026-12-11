"""Per-task binary eval metric (balanced accuracy, AUROC, and average)."""

from __future__ import annotations

import numpy as np
import torch

from ctfm.data.datasets.ct_classification import CANONICAL_TASKS, NUM_TASKS
from ctfm.metrics.base import CTFMMetric, MetricResult


class CVPR26PerTaskEvalMetric(CTFMMetric):
    """Compute challenge-style binary metrics for one task.

    When ``optimize_threshold=True``, the balanced accuracy contribution to the
    final ``val_avg_balanced_accuracy_auroc_<task>`` summary is computed at the
    *best* threshold over a uniform grid of ``threshold_steps`` points in
    ``[0, 1]`` (instead of the fixed ``thr=0.5``). This matches what the
    Codabench scorer effectively rewards (balanced accuracy on the binary
    ``prediction`` column), and matters for any task whose probabilities are
    saturated above 0.5.
    The optimal threshold is also exported via the ``val_threshold_<task>``
    component, so the inference pipeline can re-use it instead of 0.5.
    """

    def __init__(
        self,
        task_name: str,
        multiplier: float = 1.0,
        arg_bindings: dict[str, str] | None = None,
        display_name: str | None = None,
        optimize_threshold: bool = False,
        threshold_steps: int = 51,
    ) -> None:
        super().__init__(multiplier=multiplier, arg_bindings=arg_bindings, display_name=display_name)
        self.task_name = task_name
        self.optimize_threshold = bool(optimize_threshold)
        self.threshold_steps = max(3, int(threshold_steps))
        self._scores: list[float] = []
        self._labels: list[int] = []

    def reset_accumulator(self) -> None:
        self._scores.clear()
        self._labels.clear()

    def merge_distributed(self, fabric: object) -> None:
        """Merge accumulated predictions across ranks before epoch reduction."""
        from ctfm.fabric import all_gather_object

        gathered = all_gather_object(fabric, (list(self._scores), list(self._labels)))
        self._scores = [x for part in gathered for x in part[0]]
        self._labels = [x for part in gathered for x in part[1]]

    @staticmethod
    def _task_column(task_name: str) -> int:
        """Map slug (e.g. ``ascites`` or ``covid``) to a column in 17-wide logits/labels."""
        for i, t in enumerate(CANONICAL_TASKS):
            if t.rsplit(":", 1)[-1] == task_name:
                return int(i)
        raise ValueError(f"task_name={task_name!r} is not a suffix in CANONICAL_TASKS.")

    def compute(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        label_mask: torch.Tensor | None = None,
    ) -> MetricResult:
        probs = predictions.detach().cpu()
        y = targets.detach().cpu()
        if label_mask is None:
            m = torch.ones_like(y, dtype=torch.bool)
        else:
            m = label_mask.detach().cpu()

        if probs.ndim == 2 and probs.shape[1] == NUM_TASKS and probs.shape[1] > 1:
            ci = self._task_column(self.task_name)
            probs = probs[:, ci]
            if y.ndim == 2 and y.shape[1] == NUM_TASKS:
                y = y[:, ci]
            if m.ndim == 2 and m.shape[1] == NUM_TASKS:
                m = m[:, ci]
        elif probs.ndim == 2 and probs.shape[1] == 1:
            probs = probs.squeeze(1)
            y = y.squeeze(1)
            m = m.squeeze(1)
        elif probs.ndim == 2 and probs.shape[1] > 1:
            # For per-task configs we still support batched [B, C] by using first valid channel.
            probs = probs[:, 0]
            y = y[:, 0]
            m = m[:, 0]

        # Per-task setups may provide scalar predictions/targets (B,) while
        # keeping canonical multi-task masks (B, 17). Collapse masks to one
        # validity flag per sample in that case.
        if probs.ndim == 1 and m.ndim == 2 and m.shape[0] == probs.shape[0]:
            m = m.any(dim=1)

        valid = m.bool()
        if valid.any():
            self._scores.extend(probs[valid].float().tolist())
            self._labels.extend(y[valid].long().tolist())

        return MetricResult.from_components_unweighted({self.display_name: torch.tensor(0.0)})

    def get_epoch_result(self) -> MetricResult | None:
        if not self._scores:
            return None

        from sklearn.metrics import roc_auc_score

        y = np.asarray(self._labels, dtype=np.int64)
        s = np.asarray(self._scores, dtype=np.float64)

        def _bacc_at(thr: float) -> float:
            pr = (s >= thr).astype(np.int64)
            tp = float(((pr == 1) & (y == 1)).sum())
            tn = float(((pr == 0) & (y == 0)).sum())
            fp = float(((pr == 1) & (y == 0)).sum())
            fn = float(((pr == 0) & (y == 1)).sum())
            sens = tp / max(tp + fn, 1.0)
            spec = tn / max(tn + fp, 1.0)
            return 0.5 * (sens + spec)

        bacc_05 = _bacc_at(0.5)
        if self.optimize_threshold:
            grid = np.linspace(0.0, 1.0, num=self.threshold_steps, dtype=np.float64)
            best_b = bacc_05
            best_thr = 0.5
            for thr in grid:
                b = _bacc_at(float(thr))
                if b > best_b:
                    best_b = b
                    best_thr = float(thr)
            balanced_acc = best_b
            opt_thr = best_thr
        else:
            balanced_acc = bacc_05
            opt_thr = 0.5

        auroc = float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else 0.0
        avg_score = 0.5 * (balanced_acc + auroc)

        k_bal = f"val_balanced_accuracy_{self.task_name}"
        k_bal_05 = f"val_balanced_accuracy_at_05_{self.task_name}"
        k_auroc = f"val_auroc_{self.task_name}"
        k_eval = f"val_eval_{self.task_name}"
        k_avg = f"val_avg_balanced_accuracy_auroc_{self.task_name}"
        k_thr = f"val_threshold_{self.task_name}"
        return MetricResult.from_components_unweighted(
            {
                k_bal: torch.tensor(balanced_acc),
                k_bal_05: torch.tensor(bacc_05),
                k_auroc: torch.tensor(auroc),
                k_eval: torch.tensor(avg_score),
                k_avg: torch.tensor(avg_score),
                k_thr: torch.tensor(opt_thr),
            }
        )
