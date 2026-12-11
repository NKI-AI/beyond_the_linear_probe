"""Optimizer parameter-group helpers for FM probe models.

Splits parameters so weight decay applies to eligible weight matrices only
(excludes biases and normalization parameters), and optionally uses different
learning rates / weight decays for backbone vs head (full fine-tune).
"""

from __future__ import annotations

import re
from typing import Any, Iterable

import torch.nn as nn


def _is_no_decay_name(name: str, param: nn.Parameter) -> bool:
    lower = name.lower()
    if name.endswith(".bias") or param.ndim <= 1:
        return True
    if "norm" in lower or "bn" in lower or "ln" in lower:
        return True
    return False


def build_decay_param_groups(
    named_params: Iterable[tuple[str, nn.Parameter]],
    *,
    lr: float,
    weight_decay: float,
) -> list[dict[str, Any]]:
    """One LR/WD, but decay vs no-decay groups."""
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for name, param in named_params:
        if not param.requires_grad:
            continue
        if _is_no_decay_name(name, param):
            no_decay.append(param)
        else:
            decay.append(param)
    groups: list[dict[str, Any]] = []
    if decay:
        groups.append({"params": decay, "lr": lr, "weight_decay": weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "lr": lr, "weight_decay": 0.0})
    return groups


def build_backbone_head_param_groups(
    named_params: Iterable[tuple[str, nn.Parameter]],
    *,
    backbone_prefixes: tuple[str, ...],
    head_prefixes: tuple[str, ...],
    backbone_lr: float,
    head_lr: float,
    backbone_weight_decay: float,
    head_weight_decay: float,
    backbone_layer_decay: float | None = None,
) -> list[dict[str, Any]]:
    """Split trainable params into backbone/head × decay/no-decay groups.

    With ``backbone_layer_decay`` (layer-wise learning-rate decay), a backbone parameter at depth ``l`` of ``L``
    gets ``backbone_lr * backbone_layer_decay ** (L - l)``; see :func:`backbone_depths`."""
    named_params = list(named_params)
    bb_decay: list[nn.Parameter] = []
    bb_no: list[nn.Parameter] = []
    head_decay: list[nn.Parameter] = []
    head_no: list[nn.Parameter] = []
    other_decay: list[nn.Parameter] = []
    other_no: list[nn.Parameter] = []

    for name, param in named_params:
        if not param.requires_grad:
            continue
        no_decay = _is_no_decay_name(name, param)
        if name.startswith(backbone_prefixes):
            (bb_no if no_decay else bb_decay).append(param)
        elif name.startswith(head_prefixes):
            (head_no if no_decay else head_decay).append(param)
        else:
            # Treat unknown trainable params as head (adapters/probes often live there).
            (other_no if no_decay else other_decay).append(param)

    head_decay.extend(other_decay)
    head_no.extend(other_no)

    groups: list[dict[str, Any]] = []
    if backbone_layer_decay is not None:
        bb_named = [(n, p) for n, p in named_params if p.requires_grad and n.startswith(backbone_prefixes)]
        depth, top = backbone_depths(bb_named)
        by_depth: dict[tuple[int, bool], list[nn.Parameter]] = {}
        for name, param in bb_named:
            by_depth.setdefault((depth[name], _is_no_decay_name(name, param)), []).append(param)
        for (d, no_decay), params in sorted(by_depth.items(), key=lambda kv: (kv[0][0], kv[0][1])):
            lr = backbone_lr * backbone_layer_decay ** (top - d)
            groups.append({"params": params, "lr": lr, "weight_decay": 0.0 if no_decay else backbone_weight_decay})
        bb_decay, bb_no = [], []

    if bb_decay:
        groups.append({"params": bb_decay, "lr": backbone_lr, "weight_decay": backbone_weight_decay})
    if bb_no:
        groups.append({"params": bb_no, "lr": backbone_lr, "weight_decay": 0.0})
    if head_decay:
        groups.append({"params": head_decay, "lr": head_lr, "weight_decay": head_weight_decay})
    if head_no:
        groups.append({"params": head_no, "lr": head_lr, "weight_decay": 0.0})
    return groups


_BLOCK_RE = re.compile(r"^(.*?blocks\.\d+)\.")


def backbone_depths(named_params: list[tuple[str, nn.Parameter]]) -> tuple[dict[str, int], int]:
    """Depth of every backbone parameter for layer-wise LR decay, from module order.

    Parameters inside the k-th distinct ``...blocks.<i>.`` module (in registration order, so the blocks of several
    stages or of a backbone followed by a feature combiner are numbered consecutively) have depth k; a parameter outside
    any block gets the depth of the blocks seen before it (embeddings before the first block: 0; a final norm or the
    embeddings of a later stage: the last block before it). Returns ``(depth by name, deepest depth)``."""
    seen: dict[str, int] = {}
    depth: dict[str, int] = {}
    for name, _ in named_params:
        m = _BLOCK_RE.match(name)
        if m:
            depth[name] = seen.setdefault(m.group(1), len(seen) + 1)
        else:
            depth[name] = len(seen)
    return depth, max(depth.values(), default=0)
