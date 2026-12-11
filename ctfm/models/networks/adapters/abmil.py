"""Attention-based multiple instance learning (ABMIL) pooling.

This module implements **gated attention MIL** (Ilse et al., *Attention-based Deep
Multiple Instance Learning*; gated variant widely used in computational pathology)
for bags of instance embeddings :math:`\\{h_i\\}_{i=1}^N \\subset \\mathbb{R}^D`.

Given instance features ``x`` of shape ``(B, N, D)``:

1. **Gated attention** computes per-instance scores using two linear projections
   and an elementwise gate (stronger than single tanh for CT / heterogeneous bags).

2. **Softmax** normalises scores across instances → attention weights
   :math:`a \\in \\Delta^{N-1}`.

3. **Weighted mean** aggregates instances into a bag embedding
   :math:`z = \\sum_i a_i h_i`.

References
----------
Ilse, Tomczak, Welling — *Attention-based Deep Multiple Instance Learning*
(CIRM/ICML workshop).  The gated form follows common practice in MIL surveys.

Notes
-----
* Gradients flow to **all** instances weighted by ``a``; unused instances still
  receive small mass unless softmax saturates.
* For interpretability, forward returns ``attention_weights`` of shape ``(B, N)``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedAttentionMILPool(nn.Module):
    """Gated attention mechanism + weighted mean pool over instance dimension.

    Parameters
    ----------
    in_features:
        Instance embedding dimension ``D`` (last axis of ``(B, N, D)``).
    hidden_features:
        Inner attention dimension (capacity of the tanh/sigmoid gate).

    Attributes
    ----------
    V, U:
        Linear maps ``D → hidden_features`` for the tanh branch and sigmoid gate.
    w:
        Linear map ``hidden_features → 1`` producing logits before softmax.
    """

    def __init__(self, in_features: int, hidden_features: int) -> None:
        super().__init__()
        if in_features < 1:
            raise ValueError(f"in_features must be >= 1, got {in_features}.")
        if hidden_features < 1:
            raise ValueError(f"hidden_features must be >= 1, got {hidden_features}.")

        self.in_features = int(in_features)
        self.hidden_features = int(hidden_features)

        self.V = nn.Linear(self.in_features, self.hidden_features, bias=True)
        self.U = nn.Linear(self.in_features, self.hidden_features, bias=True)
        self.w = nn.Linear(self.hidden_features, 1, bias=True)

        nn.init.xavier_uniform_(self.V.weight)
        nn.init.xavier_uniform_(self.U.weight)
        nn.init.xavier_uniform_(self.w.weight)
        nn.init.zeros_(self.V.bias)
        nn.init.zeros_(self.U.bias)
        nn.init.zeros_(self.w.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute bag embedding and attention weights.

        Parameters
        ----------
        x:
            Instance tensor ``(B, N, D)``.

        Returns
        -------
        z:
            Bag embedding ``(B, D)`` — weighted mean of rows of ``x``.
        a:
            Attention weights ``(B, N)``, rows sum to 1.
        """
        if x.ndim != 3:
            raise ValueError(f"Expected (B, N, D); got shape {tuple(x.shape)}.")
        b, n, d = x.shape
        if d != self.in_features:
            raise ValueError(f"Last dim {d} != in_features {self.in_features}.")

        # Gated attention: (B, N, L)
        h = torch.tanh(self.V(x)) * torch.sigmoid(self.U(x))
        logits = self.w(h).squeeze(-1)  # (B, N)
        a = F.softmax(logits, dim=1)
        z = torch.bmm(a.unsqueeze(1), x).squeeze(1)  # (B, D)
        return z, a


__all__ = ["GatedAttentionMILPool"]
