"""Epoch-level balanced accuracy for masked multi-task binary labels (threshold 0.5)."""

from __future__ import annotations

import numpy as np
import torch

from ctfm.metrics.base import CTFMMetric, MetricResult


class BalancedAccuracyMetric(CTFMMetric):
    """Macro-averaged balanced accuracy over tasks (``predictions >= 0.5`` as positive class)."""

    def __init__(
        self,
        task_names: list[str] | None = None,
        multiplier: float = 1.0,
        arg_bindings: dict[str, str] | None = None,
        display_name: str | None = None,
    ) -> None:
        super().__init__(multiplier=multiplier, arg_bindings=arg_bindings, display_name=display_name)
        self.task_names = task_names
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
        return MetricResult.from_components_unweighted({self.display_name: torch.tensor(0.0)})

    def get_epoch_result(self) -> MetricResult | None:
        if not self._preds:
            return None
        from sklearn.metrics import balanced_accuracy_score

        p = np.concatenate(self._preds, axis=0)
        y = np.concatenate(self._targets, axis=0)
        m = np.concatenate(self._masks, axis=0)
        names = self.task_names or [f"task_{i}" for i in range(y.shape[1])]
        components: dict[str, torch.Tensor] = {}
        vals: list[float] = []
        for i, name in enumerate(names):
            valid = m[:, i].astype(bool)
            if valid.sum() < 1:
                continue
            yt = y[valid, i].astype(np.int64)
            pi = p[valid, i]
            pr = (pi >= 0.5).astype(np.int64)
            if len(np.unique(yt)) < 2:
                continue
            v = float(balanced_accuracy_score(yt, pr))
            components[f"balanced_accuracy/{name}"] = torch.tensor(v)
            vals.append(v)
        if not vals:
            return MetricResult.from_components_unweighted({self.display_name: torch.tensor(0.0)})
        components[self.display_name] = torch.tensor(float(np.mean(vals)))
        return MetricResult.from_components_unweighted(components)
