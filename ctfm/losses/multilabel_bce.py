"""Masked multi-label BCE loss."""

import torch
import torch.nn.functional as F

from ctfm.losses.base import CTFMLoss, LossResult


class MultiLabelBCELoss(CTFMLoss):
    """Binary cross-entropy with optional label mask and class weights.

    ``reduction``:

    * ``masked_mean`` (default) — mean over the labelled entries.
    * ``sum_tasks_mean_batch`` — sum over the labelled tasks of each sample, mean
      over the batch. A label then carries the same gradient whether the sample
      is single-task ``(B, 1)`` or multi-label ``(B, T)``; with ``masked_mean`` a
      12-label AMOS case gives each head 1/12 of a pertask step.
    """

    _REDUCTIONS = ("masked_mean", "sum_tasks_mean_batch")

    def __init__(
        self,
        multiplier: float = 1.0,
        arg_bindings: dict[str, str] | None = None,
        display_name: str | None = None,
        pos_weight_list: list[float] | None = None,
        reduction: str = "masked_mean",
    ) -> None:
        super().__init__(multiplier=multiplier, arg_bindings=arg_bindings, display_name=display_name)
        if pos_weight_list is not None:
            self.register_buffer("pos_weight", torch.tensor(pos_weight_list, dtype=torch.float32))
        else:
            self.pos_weight = None
        if reduction not in self._REDUCTIONS:
            raise ValueError(f"reduction must be one of {self._REDUCTIONS}, got {reduction!r}")
        self.reduction = reduction

    def compute(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        label_mask: torch.Tensor | None = None,
    ) -> LossResult:
        pos_w = self.pos_weight.to(pred.device) if isinstance(self.pos_weight, torch.Tensor) else None
        per_entry = F.binary_cross_entropy_with_logits(pred, target.float(), pos_weight=pos_w, reduction="none")
        if label_mask is None:
            if self.reduction == "sum_tasks_mean_batch" and per_entry.ndim >= 2:
                loss_val = per_entry.flatten(1).sum(dim=1).mean()
            else:
                loss_val = per_entry.mean()
        else:
            m = label_mask.float()
            if m.shape != per_entry.shape:
                # Per-task binary setup may provide a scalar prediction/target (B,)
                # together with canonical multi-task masks (B, num_tasks). Collapse
                # mask rows to one scalar weight per sample in that case.
                if per_entry.ndim == 1 and m.ndim == 2 and m.shape[0] == per_entry.shape[0]:
                    m = m.any(dim=1).float()
                elif (
                    per_entry.ndim == 2 and per_entry.shape[1] == 1 and m.ndim == 2 and m.shape[0] == per_entry.shape[0]
                ):
                    m = m.any(dim=1, keepdim=True).float()
                else:
                    raise ValueError(
                        f"label_mask shape {tuple(m.shape)} is incompatible with per-entry BCE shape {tuple(per_entry.shape)}."
                    )
            if self.reduction == "sum_tasks_mean_batch":
                loss_val = (per_entry * m).sum() / float(per_entry.shape[0])
            else:
                loss_val = (per_entry * m).sum() / m.sum().clamp(min=1.0)
        return LossResult.from_components_unweighted({self.display_name: loss_val})
