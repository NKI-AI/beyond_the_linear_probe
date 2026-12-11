"""Joint multi-task CVPR26 eval metric: balanced acc, AUROC, and their average.

Outputs a flat dictionary that mirrors the CVPR-26 Task-2 leaderboard:

* ``val_balanced_accuracy/<task>``      — per-task BalAcc (one per CANONICAL_TASKS entry).
* ``val_auroc/<task>``                  — per-task AUROC.
* ``val_balanced_accuracy``             — macro-mean across the valid tasks.
* ``val_auroc``                         — macro-mean across the valid tasks.
* ``val_avg_balanced_accuracy_auroc``   — ``0.5 * (BalAcc + AUROC)``, the headline scalar.

The macro means **only** average across columns that had at least 2 valid samples
**and** at least 2 unique labels in the validation set, matching the leaderboard
(it would otherwise reward producing constant labels for never-validated tasks).
"""

from __future__ import annotations

import re
from typing import Iterable

import numpy as np
import torch

from ctfm.metrics.base import CTFMMetric, MetricResult


def _sanitise_task_name(name: str) -> str:
    """Make a task slug safe to use as a TensorBoard tag fragment.

    TensorBoard tolerates ``/`` (creates groups) and most ASCII characters, but
    some viewers choke on ``:``. Replace it with ``__`` so each task still
    parses back to ``dataset:target`` while remaining a valid filename / event
    name. The first ``/`` separates the metric family from the per-task slug.
    """
    return re.sub(r"[^A-Za-z0-9_./-]", "_", name).replace(":", "__")


class CVPR26JointEvalMetric(CTFMMetric):
    """Compute challenge-style joint metrics over all tasks.

    Args:
        task_names: Optional list of human-readable task names of length ``num_tasks``.
            If :obj:`None`, defaults to :data:`CANONICAL_TASKS` (the 17-task layout) when
            ``num_tasks=17`` at first ``compute()`` call, else falls back to ``task_<i>``.
        optimize_balanced_threshold: If :obj:`True`, do a grid search over
            ``[0, 1]`` with ``threshold_steps`` candidates and report the BEST
            BalAcc per task (matches the leaderboard's per-task threshold optimisation).
            If :obj:`False`, threshold is fixed at ``0.5``.
        threshold_steps: Number of candidate thresholds when
            ``optimize_balanced_threshold=True``.
        multiplier, arg_bindings, display_name: Forwarded to :class:`CTFMMetric`.
    """

    def __init__(
        self,
        task_names: list[str] | None = None,
        optimize_balanced_threshold: bool = False,
        threshold_steps: int = 101,
        multiplier: float = 1.0,
        arg_bindings: dict[str, str] | None = None,
        display_name: str | None = None,
    ) -> None:
        super().__init__(multiplier=multiplier, arg_bindings=arg_bindings, display_name=display_name)
        self.task_names = list(task_names) if task_names else None
        self.optimize_balanced_threshold = bool(optimize_balanced_threshold)
        self.threshold_steps = max(3, int(threshold_steps))
        self._preds: list[np.ndarray] = []
        self._targets: list[np.ndarray] = []
        self._masks: list[np.ndarray] = []

    def reset_accumulator(self) -> None:
        self._preds.clear()
        self._targets.clear()
        self._masks.clear()

    def merge_distributed(self, fabric: object) -> None:
        from ctfm.fabric import all_gather_object

        state = (self._preds, self._targets, self._masks)
        gathered = all_gather_object(fabric, state)
        self._preds = [x for part in gathered for x in part[0]]
        self._targets = [x for part in gathered for x in part[1]]
        self._masks = [x for part in gathered for x in part[2]]

    def compute(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        label_mask: torch.Tensor | None = None,
    ) -> MetricResult:
        self._preds.append(predictions.detach().cpu().float().numpy())
        self._targets.append(targets.detach().cpu().float().numpy())
        self._masks.append(
            label_mask.detach().cpu().numpy() if label_mask is not None else np.ones(targets.shape, dtype=bool)
        )
        # The placeholder is overwritten by ``get_epoch_result`` at end of validation.
        return MetricResult.from_components_unweighted({self.display_name: torch.tensor(0.0)})

    def _resolve_task_names(self, num_tasks: int) -> list[str]:
        if self.task_names and len(self.task_names) == num_tasks:
            return list(self.task_names)

        # Lazy import to avoid hard coupling; CVPR-26 default is the 17-task layout.
        try:
            from ctfm.data.datasets.ct_classification import CANONICAL_TASKS

            if num_tasks == len(CANONICAL_TASKS):
                return list(CANONICAL_TASKS)
        except Exception:  # pragma: no cover
            pass
        return [f"task_{i}" for i in range(num_tasks)]

    def get_epoch_result(self) -> MetricResult | None:
        if not self._preds:
            return None

        from sklearn.metrics import roc_auc_score

        p = np.concatenate(self._preds, axis=0)
        y = np.concatenate(self._targets, axis=0)
        m = np.concatenate(self._masks, axis=0)
        num_tasks = y.shape[1]
        names = self._resolve_task_names(num_tasks)

        per_task_bal: dict[str, float] = {}
        per_task_auroc: dict[str, float] = {}
        bal_vals: list[float] = []
        auroc_vals: list[float] = []

        for i in range(num_tasks):
            valid = m[:, i].astype(bool)
            if valid.sum() < 2:
                continue

            yt = y[valid, i].astype(np.int64)
            pi = p[valid, i].astype(np.float64)

            # NaN / Inf guard - rare but we'd rather skip a task than poison the macro mean.
            if not np.isfinite(pi).all():
                continue

            unique_labels = np.unique(yt)
            if len(unique_labels) < 2:
                # Single-class task; BalAcc/AUROC are degenerate. Skip it from the
                # macro mean but still emit a constant 0.5 per-task value so the
                # TensorBoard timeline stays continuous.
                per_task_bal[names[i]] = 0.5
                per_task_auroc[names[i]] = 0.5
                continue

            def _bal_at_threshold(th: float) -> float:
                pr = (pi >= th).astype(np.int64)
                tp = float(((pr == 1) & (yt == 1)).sum())
                tn = float(((pr == 0) & (yt == 0)).sum())
                fp = float(((pr == 1) & (yt == 0)).sum())
                fn = float(((pr == 0) & (yt == 1)).sum())
                sensitivity = tp / max(tp + fn, 1.0)
                specificity = tn / max(tn + fp, 1.0)
                return 0.5 * (sensitivity + specificity)

            if self.optimize_balanced_threshold:
                grid = np.linspace(0.0, 1.0, num=self.threshold_steps, dtype=np.float64)
                bal = max(float(_bal_at_threshold(float(th))) for th in grid)
            else:
                bal = float(_bal_at_threshold(0.5))

            auroc = float(roc_auc_score(yt, pi))

            per_task_bal[names[i]] = bal
            per_task_auroc[names[i]] = auroc
            bal_vals.append(bal)
            auroc_vals.append(auroc)

        components: dict[str, torch.Tensor] = {}
        for name, v in per_task_bal.items():
            components[f"val_balanced_accuracy/{_sanitise_task_name(name)}"] = torch.tensor(v)
        for name, v in per_task_auroc.items():
            components[f"val_auroc/{_sanitise_task_name(name)}"] = torch.tensor(v)

        macro_bal = float(np.mean(bal_vals)) if bal_vals else 0.0
        macro_auroc = float(np.mean(auroc_vals)) if auroc_vals else 0.0
        components["val_balanced_accuracy"] = torch.tensor(macro_bal)
        components["val_auroc"] = torch.tensor(macro_auroc)
        components["val_avg_balanced_accuracy_auroc"] = torch.tensor(0.5 * (macro_bal + macro_auroc))
        return MetricResult.from_components_unweighted(components)


__all__ = ["CVPR26JointEvalMetric"]


# Silence unused-import warnings.
_ = Iterable
