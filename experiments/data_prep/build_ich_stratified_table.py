#!/usr/bin/env python3
"""Build RSNA2019 ICH stratified train table (~5k); keep full val/test.

Writes ``patient_table_stratified_5k.csv`` next to ``patient_table.csv``.
Keeps all epidural positives; other labels scaled to preserve prevalence.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = [
    "any",
    "epidural",
    "intraparenchymal",
    "intraventricular",
    "subarachnoid",
    "subdural",
]


def build(src: Path, dst: Path, target_train: int = 5000, seed: int = 42) -> None:
    df = pd.read_csv(src)
    train = df[df["split"].astype(str) == "train"].copy()
    hold = df[df["split"].astype(str) != "train"].copy()
    rng = np.random.RandomState(seed)
    y = train[LABELS].astype(float).to_numpy() > 0.5
    n, _ = y.shape
    selected = np.zeros(n, dtype=bool)
    epi = LABELS.index("epidural")
    selected[y[:, epi]] = True
    scale = target_train / n
    pos_counts = y.sum(axis=0).astype(int)
    target_pos = np.maximum(np.round(pos_counts * scale).astype(int), 0)
    target_pos[epi] = int(pos_counts[epi])
    for lab_i in np.argsort(pos_counts):
        need = int(target_pos[lab_i] - y[selected, lab_i].sum())
        if need <= 0:
            continue
        cand = np.where(y[:, lab_i] & ~selected)[0]
        if cand.size == 0:
            continue
        rng.shuffle(cand)
        selected[cand[:need]] = True
    remaining = target_train - int(selected.sum())
    if remaining < 0:
        raise RuntimeError(f"selected {selected.sum()} > target {target_train}")
    if remaining > 0:
        leftover = np.where(~selected)[0]
        cur_pos = y[selected].sum(axis=0).astype(float)
        under = np.maximum(target_pos - cur_pos, 0.0)
        denom = np.maximum(target_pos.astype(float), 1.0)
        scores = (y[leftover].astype(float) * (under / denom)).sum(axis=1)
        scores = scores + 0.15 * (~y[leftover, LABELS.index("any")]).astype(float)
        scores = scores + rng.uniform(0, 1e-6, size=scores.shape)
        selected[leftover[np.argsort(-scores)[:remaining]]] = True
    out = pd.concat([train.iloc[np.where(selected)[0]], hold], axis=0).sort_index()
    dst.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dst, index=False)
    print(f"wrote {dst} splits={out['split'].value_counts().to_dict()}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True, help="full RSNA19 ICH patient table (patient_table.csv)")
    ap.add_argument("--dst", type=Path, required=True, help="output table (patient_table_stratified_5k.csv)")
    ap.add_argument("--target-train", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    build(args.src, args.dst, target_train=args.target_train, seed=args.seed)


if __name__ == "__main__":
    main()
