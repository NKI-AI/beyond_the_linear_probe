"""Low-Rank Adaptation (LoRA) for transformer linear layers.

LoRA (Hu et al., 2022 – arXiv:2106.09685) augments a frozen pre-trained weight
matrix ``W₀ ∈ ℝ^{d_out × d_in}`` with a trainable low-rank decomposition::

    W = W₀ + (α / r) · B · A,   A ∈ ℝ^{r × d_in},  B ∈ ℝ^{d_out × r}

where ``r ≪ min(d_in, d_out)`` is the rank and ``α`` is a scaling factor.
During training only ``A`` and ``B`` are updated; ``W₀`` and its bias (if any)
are kept frozen.

Standard initialisation:
- ``A``:  Kaiming-uniform (same as ``nn.Linear`` default).
- ``B``:  zeros — ensures the adaptation starts as an identity bypass.

This module provides:

* :class:`LoRALinear` – a drop-in replacement for ``nn.Linear`` with LoRA.
* :func:`apply_lora_to_module` – recursively replace target ``nn.Linear`` sub-
  modules in any ``nn.Module`` with :class:`LoRALinear`.
* :func:`get_lora_params` – collect only the trainable LoRA parameters.
* :func:`freeze_non_lora_params` – freeze all parameters that are not LoRA A/B
  matrices.
"""

from __future__ import annotations

import math
import re
from typing import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """``nn.Linear`` wrapper augmented with a trainable low-rank adaptation.

    Parameters
    ----------
    linear:
        The pre-trained ``nn.Linear`` whose weights will be **frozen**.  The
        module is stored as ``self.linear`` and its parameters are immediately
        set to ``requires_grad=False``.
    r:
        LoRA rank.  Must be ``≥ 1`` and ``< min(in_features, out_features)``.
    alpha:
        Scaling factor.  The effective scaling applied to the low-rank term is
        ``alpha / r``.  Setting ``alpha = r`` makes the scaling equal to 1.
        A common choice is ``alpha = 2r`` (doubling the effective rank signal).
    dropout:
        Dropout probability applied to the activations **before** the low-rank
        branch (standard LoRA dropout).
    """

    def __init__(
        self,
        linear: nn.Linear,
        r: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
        rank_stabilized: bool = False,
    ) -> None:
        super().__init__()
        if r < 1:
            raise ValueError(f"LoRA rank r must be >= 1, got {r}.")

        self.linear = linear
        # Freeze the original pre-trained weights
        linear.weight.requires_grad_(False)
        if linear.bias is not None:
            linear.bias.requires_grad_(False)

        in_features = linear.in_features
        out_features = linear.out_features
        self.r = r
        self.rank_stabilized = bool(rank_stabilized)
        # rsLoRA (Kalajdzievski, 2023): scale by alpha / sqrt(r) instead of alpha / r so that the
        # update magnitude does not shrink with the rank.
        self.scaling = alpha / math.sqrt(r) if self.rank_stabilized else alpha / r

        # Low-rank matrices – these are the only trainable parameters
        self.lora_A = nn.Parameter(torch.empty(r, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))

        self.lora_dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialise A with Kaiming-uniform; B with zeros."""
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute ``W₀ x + (α/r) B A x``."""
        base_out = self.linear(x)
        lora_out = F.linear(F.linear(self.lora_dropout(x), self.lora_A), self.lora_B) * self.scaling
        return base_out + lora_out

    def extra_repr(self) -> str:
        lin = self.linear
        return (
            f"in_features={lin.in_features}, out_features={lin.out_features}, "
            f"r={self.r}, scaling={self.scaling:.4f}, rank_stabilized={self.rank_stabilized}"
        )


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

#: Default set of Linear sub-module name patterns targeted by LoRA.
#: Matches attention QKV projections, output projections, and MLP layers.
DEFAULT_LORA_TARGET_NAMES: tuple[str, ...] = ("qkv", "proj", "linear1", "linear2")


def apply_lora_to_module(
    module: nn.Module,
    r: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
    target_names: tuple[str, ...] = DEFAULT_LORA_TARGET_NAMES,
    exclude_pattern: str | None = None,
    include_path_pattern: str | None = None,
    rank_stabilized: bool = False,
) -> int:
    """Replace matching ``nn.Linear`` layers in *module* with :class:`LoRALinear`.

    The function walks the full module tree.  A leaf ``nn.Linear`` is replaced
    when **all** of the following conditions hold:

    1. Its local name (the attribute name on its parent module) matches one of
       the strings in *target_names* exactly.
    2. Its fully-qualified path within *module* does **not** match
       *exclude_pattern* (if provided).
    3. Its fully-qualified path within *module* **does** match
       *include_path_pattern* (if provided) – enabling layer-selective LoRA.

    Parameters
    ----------
    module:
        The root ``nn.Module`` to modify **in-place**.
    r:
        LoRA rank applied to all matched layers.
    alpha:
        LoRA alpha scaling factor.
    dropout:
        Dropout probability for the LoRA branch.
    target_names:
        Tuple of child-attribute names to target (e.g. ``("qkv", "proj")``).
    exclude_pattern:
        Optional regex pattern; any fully-qualified parameter path matching
        this expression is skipped entirely (including recursion into children).
        Example: ``"downsample"`` leaves patch-merging layers untouched.
    include_path_pattern:
        Optional regex pattern; a ``nn.Linear`` is only replaced when its
        fully-qualified path **matches** this pattern.  The tree is still
        traversed fully so that deep matches are found; the pattern only gates
        the replacement step.  Example: ``"layers[34]"`` restricts LoRA to
        SwinViT stages 2 and 3 (layers3/layers4 in MONAI's naming).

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
                continue  # skip this entire subtree
            if isinstance(child_module, nn.Linear) and child_name in target_names:
                # Apply include filter: skip replacement but still allow recursion
                if include_re is None or include_re.search(full_path):
                    lora_layer = LoRALinear(child_module, r=r, alpha=alpha, dropout=dropout, rank_stabilized=rank_stabilized)
                    setattr(parent, child_name, lora_layer)
                    replaced += 1
            else:
                _apply(child_module, full_path)

    _apply(module, "")
    return replaced


def get_lora_params(module: nn.Module) -> list[nn.Parameter]:
    """Return the LoRA-A and LoRA-B parameters in *module* (trainable only).

    Parameters
    ----------
    module:
        Any ``nn.Module`` that may contain :class:`LoRALinear` sub-modules.

    Returns
    -------
    list[nn.Parameter]
        A flat list of ``lora_A`` and ``lora_B`` parameter tensors.
    """
    params: list[nn.Parameter] = []
    for m in module.modules():
        if isinstance(m, LoRALinear):
            params.extend([m.lora_A, m.lora_B])
    return params


def freeze_non_lora_params(module: nn.Module) -> int:
    """Freeze all parameters in *module* that do **not** belong to LoRA A/B.

    Parameters
    ----------
    module:
        The root ``nn.Module`` to modify in-place.

    Returns
    -------
    int
        Number of parameter tensors frozen.
    """
    lora_param_ids = {id(p) for p in get_lora_params(module)}
    frozen = 0
    for param in module.parameters():
        if id(param) not in lora_param_ids:
            param.requires_grad_(False)
            frozen += 1
    return frozen


def count_lora_parameters(module: nn.Module) -> tuple[int, int]:
    """Count trainable LoRA parameters vs total backbone parameters.

    Returns
    -------
    tuple[int, int]
        ``(lora_trainable, total)``
    """
    lora_trainable = sum(p.numel() for p in get_lora_params(module))
    total = sum(p.numel() for p in module.parameters())
    return lora_trainable, total


def iter_lora_layers(module: nn.Module) -> Iterator[tuple[str, LoRALinear]]:
    """Iterate over all :class:`LoRALinear` sub-modules with their full names."""
    for name, m in module.named_modules():
        if isinstance(m, LoRALinear):
            yield name, m


def unfreeze_attention_modules(
    module: nn.Module,
    target_names: tuple[str, ...] = DEFAULT_LORA_TARGET_NAMES,
    include_path_pattern: str | None = None,
    exclude_pattern: str | None = None,
) -> tuple[int, int]:
    """Make every attention module that LoRA would target fully trainable (attention-only fine-tuning).

    Walks *module* with the same matching rules as :func:`apply_lora_to_module`; for every
    ``nn.Linear`` that would be adapted, the **parent** module (the attention block holding the
    q/k/v and output projections) has all of its parameters set to ``requires_grad=True``.
    Nothing else is touched, so call this after freezing the backbone.

    Returns
    -------
    tuple[int, int]
        ``(number of attention modules unfrozen, number of parameter tensors unfrozen)``.
    """
    exclude_re = re.compile(exclude_pattern) if exclude_pattern else None
    include_re = re.compile(include_path_pattern) if include_path_pattern else None
    seen: set[int] = set()
    n_params = 0

    def _walk(parent: nn.Module, prefix: str) -> None:
        nonlocal n_params
        for child_name, child_module in list(parent.named_children()):
            full_path = f"{prefix}.{child_name}" if prefix else child_name
            if exclude_re and exclude_re.search(full_path):
                continue
            if isinstance(child_module, nn.Linear) and child_name in target_names:
                if (include_re is None or include_re.search(full_path)) and id(parent) not in seen:
                    seen.add(id(parent))
                    for p in parent.parameters():
                        p.requires_grad_(True)
                        n_params += 1
            else:
                _walk(child_module, full_path)

    _walk(module, "")
    return len(seen), n_params
