#!/usr/bin/env python3
"""Evaluate a finished segmentation run at its selected checkpoint and write the per-case Dice file.

Runs that finished before the per-case hook existed have ``checkpoints/best/best_val_metric_val_dice.{pt,txt}``
but no ``val_case_metrics/iter_<best>/dice.csv``. This script rebuilds the training environment from the run's
YAML in a scratch directory, loads the best checkpoint (trainable-only, non-strict, exactly as a resume does),
runs the trainer's own validation over the val and test datasets with the run's hooks (so
``ValidationCaseJsonHook`` writes ``dice.csv`` at the checkpoint's iteration) and copies that file into the run
directory. Nothing else in the run directory is touched. The recomputed validation macro Dice is compared with
``best_value`` recorded at training time; a mismatch larger than ``--tol`` aborts before copying.

    python evaluate_checkpoint.py --yaml <run yaml> --exp <run dir> --scratch <dir> [--force] [--tol 2e-3]
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd
from lightning.fabric import Fabric

from ctfm.config.registry import initialize_registry
from ctfm.environment import TrainingEnvironment

BEST_TXT = "best_val_metric_val_dice.txt"
BEST_PT = "best_val_metric_val_dice.pt"


def read_best(exp: Path) -> tuple[int, float]:
    """(iteration, best_value) from checkpoints/best/best_val_metric_val_dice.txt."""
    txt = exp / "checkpoints" / "best" / BEST_TXT
    fields = dict(line.split(":", 1) for line in txt.read_text().splitlines() if ":" in line)
    return int(fields["iteration"].strip()), float(fields["best_value"].strip())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yaml", type=Path, required=True)
    ap.add_argument("--exp", type=Path, required=True, help="run directory holding checkpoints/ and logs/")
    ap.add_argument("--scratch", type=Path, required=True, help="scratch root; the environment is built under it")
    ap.add_argument("--force", action="store_true", help="recompute even if dice.csv exists")
    ap.add_argument("--tol", type=float, default=2e-3, help="max |recomputed - recorded| val macro Dice")
    ap.add_argument("--no-copy", action="store_true", help="compute and compare with an existing dice.csv, copy nothing")
    args = ap.parse_args()

    exp = args.exp.resolve()
    best_iter, best_value = read_best(exp)
    ckpt = exp / "checkpoints" / "best" / BEST_PT
    if not ckpt.is_file():
        print(f"FAIL no checkpoint {ckpt}", flush=True)
        return 2
    target = exp / "val_case_metrics" / f"iter_{best_iter:06d}" / "dice.csv"
    if target.is_file() and not args.force and not args.no_copy:
        print(f"SKIP {target} exists", flush=True)
        return 0

    scratch_root = args.scratch.resolve() / exp.parent.name
    scratch_root.mkdir(parents=True, exist_ok=True)
    initialize_registry()  # the train.py entry point does this before building the environment
    fabric = Fabric(accelerator="cuda", devices=1, precision="bf16-mixed")
    fabric.launch()
    env = TrainingEnvironment(
        cfg_path=str(args.yaml),
        save_dir=str(scratch_root),
        fabric=fabric,
        experiment_name=exp.name,
        resume_training=True,
        resume_checkpoint_path=ckpt,
    )
    loaded_iter = int(env.engine.engine_state.iteration)
    if loaded_iter != best_iter:
        print(f"FAIL checkpoint iteration {loaded_iter} != recorded best iteration {best_iter}", flush=True)
        return 3
    dls = env.engine.create_val_dataloaders()
    if not dls:
        print("FAIL no validation dataloaders in the YAML", flush=True)
        return 4
    metrics = env.engine.trainer.validate(dls)
    recomputed = float(metrics.get("val/metric/val_dice", float("nan")))
    produced = env.experiment_dir / "val_case_metrics" / f"iter_{best_iter:06d}" / "dice.csv"
    if not produced.is_file():
        print(f"FAIL hook did not write {produced}", flush=True)
        return 5
    if abs(recomputed - best_value) > args.tol:
        print(f"FAIL recomputed val macro Dice {recomputed:.4f} differs from recorded {best_value:.4f} (tol {args.tol})", flush=True)
        return 6
    df = pd.read_csv(produced)
    if args.no_copy:
        if target.is_file():
            old = pd.read_csv(target)
            m = old.merge(df, on=["case_id", "split", "class_index"], suffixes=("_old", "_new"))
            print(f"COMPARE rows old={len(old)} new={len(df)} matched={len(m)} max|dice diff|={float((m.dice_old - m.dice_new).abs().max()):.6f} valid mismatches={int((m.valid_old != m.valid_new).sum())}", flush=True)
        print(f"OK(no-copy) {exp} iter={best_iter} val_macro={recomputed:.4f} (recorded {best_value:.4f})", flush=True)
        return 0
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(produced, target)
    summ = df[df.valid == 1].groupby("split").dice.mean().to_dict()
    print(f"OK {exp} iter={best_iter} val_macro={recomputed:.4f} (recorded {best_value:.4f}) rows={len(df)} mean_dice={summ}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
