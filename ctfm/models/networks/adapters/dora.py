"""Weight-Decomposed Low-Rank Adaptation (DoRA).

DoRA (Liu et al., 2024 – arXiv:2402.09353) extends LoRA by decoupling the
*magnitude* and *direction* components of each weight matrix:

.. math::

    W_0 = m \\odot \\hat{V}, \\quad
    \\hat{V} = \\frac{W_0}{\\|W_0\\|_c}

where :math:`m = \\|W_0\\|_c \\in \\mathbb{R}^{d_{out} \\times 1}` is the
per-row (column-wise) norm and :math:`\\hat{V}` is the direction matrix.

During adaptation DoRA trains the magnitude vector :math:`m` freely while
applying a LoRA update to the direction:

.. math::

    W_{\\text{DoRA}} = m \\odot
        \\frac{W_0 + \\tfrac{\\alpha}{r} B A}
             {\\|W_0 + \\tfrac{\\alpha}{r} B A\\|_c}

Compared to vanilla LoRA, DoRA:

- Achieves better alignment with the weight updates seen in full fine-tuning.
- Converges faster and typically reaches higher accuracy at the same rank.
- Does **not** increase the number of trainable parameters significantly
  (adds one magnitude scalar per output neuron, i.e. ``d_out`` extra params).

**Computational note**: every forward pass materialises the full weight matrix
:math:`W_0 + \\frac{\\alpha}{r}BA`.  For the large QKV projection matrices in
VoCo-L (~3 × 1536 × 1536 = 7 M elements each) this adds moderate compute
overhead versus LoRA.  Given the competition's focus on accuracy rather than
speed this is acceptable.

This module provides:

* :class:`DoRALinear` – drop-in replacement for ``nn.Linear`` with DoRA.
* :func:`apply_dora_to_module` – recursively replace target layers.
* :func:`get_dora_params` – collect all trainable DoRA parameters.
* :func:`get_dora_magnitude_params` – collect only magnitude parameters.
"""

from __future__ import annotations

import math
import re
from typing import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

from ctfm.models.networks.adapters.lora import DEFAULT_LORA_TARGET_NAMES


class DoRALinear(nn.Module):
    """``nn.Linear`` wrapper augmented with Weight-Decomposed Low-Rank Adaptation.

    Parameters
    ----------
    linear:
        Pre-trained ``nn.Linear`` to wrap.  Its weight and bias are frozen.
    r:
        LoRA rank for the direction update.
    alpha:
        LoRA scaling factor; effective scaling = ``alpha / r``.
    dropout:
        Dropout probability applied before the low-rank branch (same position
        as in standard LoRA).
    """

    def __init__(
        self,
        linear: nn.Linear,
        r: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if r < 1:
            raise ValueError(f"DoRA rank r must be >= 1, got {r}.")

        self.linear = linear
        linear.weight.requires_grad_(False)
        if linear.bias is not None:
            linear.bias.requires_grad_(False)

        out_features = linear.out_features
        in_features = linear.in_features
        self.r = r
        self.scaling = alpha / r

        # LoRA direction matrices (A, B) – same initialisation as vanilla LoRA
        self.lora_A = nn.Parameter(torch.empty(r, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))

        # Magnitude vector: trainable per-row L2 norm, initialised to the
        # frozen weight's row norms so that DoRA starts as an identity for the
        # magnitude component.
        with torch.no_grad():
            m_init = linear.weight.norm(p=2, dim=1, keepdim=True)  # (out, 1)
        self.magnitude = nn.Parameter(m_init.clone())

        self.lora_dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute DoRA forward pass.

        Steps:

        1. Compute adapted weight: ``W = W_0 + (α/r) B A``.
        2. Normalise each row: ``\\hat{W} = W / ‖W‖_r``.
        3. Scale by magnitude: ``W_{DoRA} = m ⊙ \\hat{W}``.
        4. Apply linear: ``y = x W_{DoRA}^T + b``.
        """
        # Adapted weight matrix (d_out × d_in)
        adapted = self.linear.weight + self.scaling * (self.lora_B @ self.lora_A)

        # Per-row norm of the adapted weight; clamp to avoid division by zero
        row_norm = adapted.norm(p=2, dim=1, keepdim=True).clamp(min=1e-8)

        # Magnitude-scaled normalised weight
        dora_weight = (self.magnitude / row_norm) * adapted

        return F.linear(self.lora_dropout(x), dora_weight, self.linear.bias)

    def extra_repr(self) -> str:
        lin = self.linear
        return (
            f"in_features={lin.in_features}, out_features={lin.out_features}, "
            f"r={self.r}, scaling={self.scaling:.4f}"
        )


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


def apply_dora_to_module(
    module: nn.Module,
    r: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
    target_names: tuple[str, ...] = DEFAULT_LORA_TARGET_NAMES,
    exclude_pattern: str | None = None,
    include_path_pattern: str | None = None,
) -> int:
    """Replace matching ``nn.Linear`` layers in *module* with :class:`DoRALinear`.

    Signature is identical to
    :func:`~ctfm.models.networks.adapters.lora.apply_lora_to_module`; refer to
    that function for full parameter documentation.

    Parameters
    ----------
    include_path_pattern:
        Optional regex; only layers whose full path matches are replaced.
        Enables layer-selective DoRA (e.g., ``"layers[34]"`` for SwinViT
        stages 2–3 only).

    Returns
    -------
    int
        Number of ``nn.Linear`` layers replaced.
    """
    replaced = 0
    exclude_re = re.compile(exclude_pattern) if exclude_pattern else None
    include_re = re.compile(include_path_pattern) if include_path_pattern else None

    def _apply(parent: nn.Module, prefix: str) -> None:
        nonlocal replaced
        for child_name, child_module in list(parent.named_children()):
            full_path = f"{prefix}.{child_name}" if prefix else child_name
            if exclude_re and exclude_re.search(full_path):
                continue
            if isinstance(child_module, nn.Linear) and child_name in target_names:
                if include_re is None or include_re.search(full_path):
                    setattr(parent, child_name, DoRALinear(child_module, r=r, alpha=alpha, dropout=dropout))
                    replaced += 1
            else:
                _apply(child_module, full_path)

    _apply(module, "")
    return replaced


def get_dora_params(module: nn.Module) -> list[nn.Parameter]:
    """Return all trainable DoRA parameters (A, B matrices + magnitude vectors)."""
    params: list[nn.Parameter] = []
    for m in module.modules():
        if isinstance(m, DoRALinear):
            params.extend([m.lora_A, m.lora_B, m.magnitude])
    return params


def get_dora_magnitude_params(module: nn.Module) -> list[nn.Parameter]:
    """Return only the magnitude parameters (one per DoRALinear layer)."""
    return [m.magnitude for m in module.modules() if isinstance(m, DoRALinear)]


def iter_dora_layers(module: nn.Module) -> Iterator[tuple[str, DoRALinear]]:
    """Iterate over all :class:`DoRALinear` sub-modules with their full names."""
    for name, m in module.named_modules():
        if isinstance(m, DoRALinear):
            yield name, m


def count_dora_parameters(module: nn.Module) -> tuple[int, int]:
    """Return ``(dora_trainable_params, total_params)``."""
    trainable = sum(p.numel() for p in get_dora_params(module))
    total = sum(p.numel() for p in module.parameters())
    return trainable, total
