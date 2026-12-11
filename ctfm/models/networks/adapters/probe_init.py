"""Utility for warm-starting probe weights from a phase-1 frozen-probe checkpoint.

Progressive Fine-Tuning Rationale
-----------------------------------
Training a backbone-frozen attentive probe first (phase 1), then switching to
LoRA/DoRA/AdaLoRA adaptation (phase 2) is a two-stage curriculum:

Phase 1 – Probe warm-up (frozen backbone)
    The probe learns to extract discriminative features from the frozen,
    pre-trained backbone representations.  Because only ~2–5 M probe
    parameters are updated, training is fast (~5 000 optimiser steps).
    The probe converges to a reasonable local minimum.

Phase 2 – Adapter fine-tuning (LoRA/DoRA/AdaLoRA + warm probe)
    The adapter matrices are injected and trained jointly with the already-
    warm probe.  Starting from a good probe means:

    * The backbone adapters receive informative gradient signal from the
      very first step (the classification head is already meaningful).
    * The probe does not waste capacity early on learning a random projection
      of partially-adapted backbone features.
    * Convergence is faster and more stable than training adapters +
      random probe from scratch.

This module provides :func:`load_probe_weights_from_checkpoint` which loads
just the probe sub-module weights from a Fabric-saved checkpoint file into the
current model, leaving the backbone (and any LoRA/DoRA adapters) freshly
initialised.

Checkpoint resolution logic
-------------------------------
The ``probe_init_checkpoint`` parameter accepts two forms:

``*.pt`` file path
    Load directly from that file.

Directory path (experiment directory)
    The function looks for checkpoints inside
    ``<dir>/checkpoints/`` as follows:

    1. Read ``last_checkpoint.txt`` → use the named file.
    2. If ``last_checkpoint.txt`` is absent, glob for ``best_*.pt``
       and use the most recently modified one.
    3. If no best checkpoint exists, fall back to the most recent
       ``model_*.pt`` file.

This allows the phase-2 YAML to reference just the phase-1 experiment
**directory** rather than an exact filename, so the jobscript does not need
to know the iteration number or metric value at the time of submission.
"""

from __future__ import annotations

import logging
from pathlib import Path

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def _iteration_of_checkpoint(path: Path) -> int | None:
    """Return the training iteration stored in ``path``, if available."""
    stem = path.stem  # model_4000 / best_...
    if stem.startswith("model_"):
        suffix = stem[len("model_") :]
        if suffix.isdigit():
            return int(suffix)
    try:
        raw = torch.load(str(path), map_location="cpu", weights_only=False)
    except Exception as exc:  # noqa: BLE001 — best-effort metadata read
        logger.warning("Could not read iteration from %s: %s", path, exc)
        return None
    if isinstance(raw, dict) and "iteration" in raw:
        try:
            return int(raw["iteration"])
        except (TypeError, ValueError):
            return None
    return None


def _resolve_ckpt_dir(ref: Path) -> Path:
    candidates = [ref / "checkpoints"]
    if ref.is_dir():
        candidates.extend(sorted(p / "checkpoints" for p in ref.iterdir() if p.is_dir()))
    ckpt_dir = next((c for c in candidates if c.is_dir()), None)
    if ckpt_dir is None:
        raise FileNotFoundError(
            f"probe_init_checkpoint directory '{ref}' has no 'checkpoints/' "
            f"sub-directory (also checked one level of nested run dirs)."
        )
    return ckpt_dir


def _resolve_with_max_iteration(ckpt_dir: Path, max_iteration: int) -> Path:
    """Return the periodic checkpoint saved exactly at ``max_iteration``.

    Two-stage methods (e.g. 4k probe + 4k adaptation) must start from the
    stage-1 model at the stage-1 budget, so this requires ``model_<N>.pt`` with
    ``N == max_iteration``. Anything else (a ``best_*`` file, an earlier
    periodic save because the parent is still running) would silently change
    what stage 2 is initialised from, so it is an error rather than a fallback.
    """
    exact = ckpt_dir / f"model_{int(max_iteration)}.pt"
    if exact.is_file():
        logger.info("probe_init_checkpoint: max_iteration=%d → %s", max_iteration, exact)
        return exact
    available = sorted(
        (p.name for p in ckpt_dir.glob("model_*.pt")),
        key=lambda n: _iteration_of_checkpoint(Path(n)) or -1,
    )
    raise FileNotFoundError(
        f"probe_init_checkpoint under '{ckpt_dir}' has no '{exact.name}'. The parent run must "
        f"have saved a periodic checkpoint at iteration {max_iteration} (save_interval must "
        f"divide it). Available periodic checkpoints: {available or 'none'}."
    )


def resolve_checkpoint_path(checkpoint_ref: str, max_iteration: int | None = None) -> Path:
    """Resolve a checkpoint reference to a concrete ``.pt`` file path.

    Parameters
    ----------
    checkpoint_ref:
        Either an absolute / relative path to a ``.pt`` file, **or** an
        experiment directory that contains a ``checkpoints/`` sub-directory.
    max_iteration:
        If set, only consider checkpoints with ``iteration <= max_iteration``
        (fair stage-1 budget for probe→adapt methods).

    Returns
    -------
    Path
        Absolute path to the resolved ``.pt`` checkpoint file.

    Raises
    ------
    FileNotFoundError
        If the reference cannot be resolved to an existing file.
    """
    ref = Path(checkpoint_ref)

    # Case 1: direct .pt file
    if ref.suffix == ".pt":
        if not ref.exists():
            raise FileNotFoundError(f"probe_init_checkpoint '{ref}' does not exist.")
        if max_iteration is not None:
            it = _iteration_of_checkpoint(ref)
            if it is not None and it > max_iteration:
                raise FileNotFoundError(
                    f"probe_init_checkpoint '{ref}' has iteration={it} > max_iteration={max_iteration}."
                )
        return ref

    # Case 2: directory – try to locate the best/last checkpoint inside
    if ref.is_dir():
        ckpt_dir = _resolve_ckpt_dir(ref)

        if max_iteration is not None:
            return _resolve_with_max_iteration(ckpt_dir, max_iteration)

        # 2a: selection checkpoint (prefer macro AUROC; fall back to composite).
        # Independent of last_checkpoint.txt, which points at a rotating periodic save.
        for selection_name in (
            "best_val_metric_val_auroc.pt",
            "best_val_metric_val_avg_balanced_accuracy_auroc.pt",
        ):
            for selection in (ckpt_dir / "best" / selection_name, ckpt_dir / selection_name):
                if selection.is_file():
                    logger.info("probe_init_checkpoint: resolved selection best → %s", selection)
                    return selection

        # 2b: last_checkpoint.txt
        last_ckpt_file = ckpt_dir / "last_checkpoint.txt"
        if last_ckpt_file.exists():
            ckpt_name = last_ckpt_file.read_text().strip()
            # last_checkpoint.txt may be relative ("best/foo.pt" or "model_N.pt")
            resolved = ckpt_dir / ckpt_name
            if resolved.exists():
                logger.info("probe_init_checkpoint: resolved via last_checkpoint.txt → %s", resolved)
                return resolved
            logger.warning(
                "last_checkpoint.txt points to '%s' but file not found; falling back to glob.",
                resolved,
            )

        # 2b: best checkpoints (flat or under best/)
        best_candidates = sorted(
            list(ckpt_dir.glob("best_*.pt")) + list(ckpt_dir.glob("best/best_*.pt")),
            key=lambda p: p.stat().st_mtime,
        )
        if best_candidates:
            resolved = best_candidates[-1]
            logger.info("probe_init_checkpoint: resolved via best_*.pt glob → %s", resolved)
            return resolved

        # 2c: latest model_*.pt
        model_candidates = sorted(ckpt_dir.glob("model_*.pt"), key=lambda p: p.stat().st_mtime)
        if model_candidates:
            resolved = model_candidates[-1]
            logger.warning(
                "probe_init_checkpoint: no best_*.pt found; using latest model_*.pt → %s",
                resolved,
            )
            return resolved

        raise FileNotFoundError(
            f"probe_init_checkpoint directory '{ref}' has no recognisable checkpoint files "
            f"(tried last_checkpoint.txt, best_*.pt, model_*.pt under {ckpt_dir})."
        )

    raise FileNotFoundError(f"probe_init_checkpoint '{ref}' is neither an existing .pt file nor a directory.")


def load_probe_weights_from_checkpoint(
    probe: nn.Module,
    checkpoint_ref: str,
    probe_attr: str = "probe",
    max_iteration: int | None = None,
) -> None:
    """Load probe sub-module weights from a Fabric-saved checkpoint.

    Only the ``probe.*`` keys from the model state dict are extracted and
    loaded into *probe*.  All other keys (backbone, LoRA adapters, …) are
    ignored.  This makes the function safe to call even when the checkpoint
    was produced by a different training mode (e.g. ``lora`` → phase 2
    initialisation with ``frozen_backbone`` weights).

    Parameters
    ----------
    probe:
        The ``nn.Module`` sub-module to load weights into (e.g.
        ``self.probe``).
    checkpoint_ref:
        A path to a ``.pt`` checkpoint file **or** a phase-1 experiment
        directory.  See :func:`resolve_checkpoint_path` for full resolution
        logic.
    probe_attr:
        The attribute name under which the probe is stored in the top-level
        model state dict.  Default ``"probe"`` works for all ``VoCoProbeModel``
        variants.

    Raises
    ------
    ValueError
        If the checkpoint contains no keys matching ``{probe_attr}.*``.
    """
    ckpt_path = resolve_checkpoint_path(checkpoint_ref, max_iteration=max_iteration)
    logger.info("Loading probe warm-start weights from '%s'.", ckpt_path)

    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)

    # Fabric saves the model under the "model" key
    model_state: dict[str, torch.Tensor] = raw.get("model", {})

    # Strip potential Fabric / DDP / FSDP wrapper prefixes
    _FABRIC_PREFIXES = ("_forward_module.", "module.")
    clean_state: dict[str, torch.Tensor] = {}
    for k, v in model_state.items():
        for pfx in _FABRIC_PREFIXES:
            if k.startswith(pfx):
                k = k[len(pfx) :]
                break
        clean_state[k] = v

    prefix = f"{probe_attr}."
    probe_state = {k[len(prefix) :]: v for k, v in clean_state.items() if k.startswith(prefix)}

    if not probe_state:
        # Possibly the checkpoint was saved with extra nesting; try a broader search
        all_keys = list(clean_state.keys())[:20]
        raise ValueError(
            f"No keys starting with '{prefix}' found in checkpoint '{ckpt_path}'. "
            f"First 20 available keys: {all_keys}"
        )

    missing, unexpected = probe.load_state_dict(probe_state, strict=True)
    if missing:
        raise ValueError(f"Missing keys when loading probe weights from '{ckpt_path}': {missing}")
    if unexpected:
        logger.warning("Unexpected keys (ignored) when loading probe weights: %s", unexpected[:10])

    n_params = sum(p.numel() for p in probe_state.values())
    logger.info(
        "Loaded %d probe parameters (%d tensors) from phase-1 checkpoint.",
        n_params,
        len(probe_state),
    )
