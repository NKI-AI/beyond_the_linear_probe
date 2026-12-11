"""Epoch-level Dice for segmentation probes.

The model computes Dice per case and class on the whole volume (sliding window)
and emits ``dice (B, C)`` plus ``dice_valid (B, C)``; this metric only
accumulates them so dense logits never leave the model. A class is *valid* for a
case when it is labelled and either the target or the prediction has foreground
(empty-vs-empty pairs carry no information and are skipped, as in the TAP-CT
protocol which reports Dice over non-background classes present).

Epoch result: ``dice/<class>`` = mean over valid cases; ``<display_name>`` =
mean over classes with at least one valid case.
"""

from __future__ import annotations

import numpy as np
import torch

from ctfm.metrics.base import CTFMMetric, MetricResult


class SegDiceMetric(CTFMMetric):
    def __init__(
        self,
        class_names: list[str] | None = None,
        multiplier: float = 1.0,
        arg_bindings: dict[str, str] | None = None,
        display_name: str | None = None,
    ) -> None:
        super().__init__(multiplier=multiplier, arg_bindings=arg_bindings, display_name=display_name)
        self.class_names = list(class_names) if class_names else None
        self._dice: list[np.ndarray] = []
        self._valid: list[np.ndarray] = []

    def reset_accumulator(self) -> None:
        self._dice.clear()
        self._valid.clear()

    def merge_distributed(self, fabric: object) -> None:
        from ctfm.fabric import all_gather_object

        gathered = all_gather_object(fabric, (self._dice, self._valid))
        self._dice = [x for part in gathered for x in part[0]]
        self._valid = [x for part in gathered for x in part[1]]

    def compute(self, dice: torch.Tensor, dice_valid: torch.Tensor) -> MetricResult:
        if dice.shape != dice_valid.shape or dice.ndim != 2:
            raise ValueError(f"dice and dice_valid must both be (B, C); got {tuple(dice.shape)} / {tuple(dice_valid.shape)}")
        self._dice.append(dice.detach().cpu().float().numpy())
        self._valid.append(dice_valid.detach().cpu().bool().numpy())
        return MetricResult.from_components_unweighted({self.display_name: torch.tensor(0.0)})

    def get_epoch_result(self) -> MetricResult | None:
        if not self._dice:
            return None
        d = np.concatenate(self._dice, axis=0)
        v = np.concatenate(self._valid, axis=0)
        names = self.class_names or [f"class_{i}" for i in range(d.shape[1])]
        if len(names) != d.shape[1]:
            raise ValueError(f"{len(names)} class_names for {d.shape[1]} dice columns")
        components: dict[str, torch.Tensor] = {}
        per_class: list[float] = []
        for i, name in enumerate(names):
            if not v[:, i].any():
                continue
            val = float(d[v[:, i], i].mean())
            components[f"dice/{name}"] = torch.tensor(val)
            per_class.append(val)
        components[self.display_name] = torch.tensor(float(np.mean(per_class)) if per_class else 0.0)
        return MetricResult.from_components_unweighted(components)


__all__ = ["SegDiceMetric"]
