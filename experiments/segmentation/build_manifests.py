#!/usr/bin/env python3
"""Write the fixed per-case split manifests of the segmentation probe suite.

    python build_manifests.py --amos22 /path/to/AMOS22/amos22 \
        --kits23 /path/to/KiTS23/dataset --msd /path/to/MSD

Every manifest is ``case_id,image,label,split`` with paths relative to the dataset
root, so the same file serves every site (roots come from ``paths.env``).

Split rules (deterministic, seed 0):

* ``amos22``: CT cases only (ids < 500). Official ``imagesTr`` → ``train``; official
  ``imagesVa`` sorted by case id, even rank → ``val``, odd rank → ``test`` (the rule
  the classification suite uses for its per-case carve).
* ``kits23`` / ``msd_pancreas`` (MSD Task07): cases sorted, shuffled once, 70/15/15.
* ``lits`` (MSD Task03_Liver = the 131 LiTS17 training volumes): 91/20/20.
* ``totalseg`` (TotalSegmentator, 117 structures): the official ``test`` split of ``meta.csv`` → ``test``; the
  official ``train`` split is shuffled once and the first ``n_val`` cases (default: as many as the official test
  split) → ``val``, the rest → ``train``. The root is the TotalSegmentator folder holding ``<case>/ct.nii.gz`` and
  the ``<case>/labels_15.nii.gz`` written by ``totalseg_labelmaps.py`` (the 15 merged structures).

MSD test images have no labels and are not used.
"""

from __future__ import annotations

import argparse
import csv
import random
import re
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent / "manifests"
SEED = 0


def _write(name: str, rows: list[tuple[str, str, str, str]], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "image", "label", "split"])
        w.writerows(rows)
    counts = {s: sum(r[3] == s for r in rows) for s in ("train", "val", "test")}
    print(f"{path}: {len(rows)} cases {counts}")
    return path


def _shuffled_split(case_ids: list[str], n_val: int, n_test: int) -> dict[str, str]:
    ids = sorted(case_ids)
    random.Random(SEED).shuffle(ids)
    split: dict[str, str] = {}
    for i, cid in enumerate(ids):
        if i < n_test:
            split[cid] = "test"
        elif i < n_test + n_val:
            split[cid] = "val"
        else:
            split[cid] = "train"
    return split


def _nifti_names(folder: Path) -> list[str]:
    # ``._foo.nii.gz`` are macOS resource forks shipped inside the MSD tarballs.
    return sorted(p.name for p in folder.iterdir() if p.name.endswith(".nii.gz") and not p.name.startswith("._"))


def build_amos22(root: Path) -> list[tuple[str, str, str, str]]:
    rows = []
    for img in _nifti_names(root / "imagesTr"):
        cid = img[: -len(".nii.gz")]
        if int(cid.split("_")[1]) >= 500:
            continue  # MRI
        rows.append((cid, f"imagesTr/{img}", f"labelsTr/{img}", "train"))
    held = [img for img in _nifti_names(root / "imagesVa") if int(img.split("_")[1][:4]) < 500]
    for rank, img in enumerate(sorted(held)):
        cid = img[: -len(".nii.gz")]
        rows.append((cid, f"imagesVa/{img}", f"labelsVa/{img}", "val" if rank % 2 == 0 else "test"))
    return rows


def build_kits23(root: Path) -> list[tuple[str, str, str, str]]:
    cases = sorted(p.name for p in root.iterdir() if re.fullmatch(r"case_\d{5}", p.name))
    cases = [c for c in cases if (root / c / "segmentation.nii.gz").is_file()]
    n = len(cases)
    n_val = round(0.15 * n)
    n_test = round(0.15 * n)
    split = _shuffled_split(cases, n_val, n_test)
    return [(c, f"{c}/imaging.nii.gz", f"{c}/segmentation.nii.gz", split[c]) for c in cases]


def build_msd(root: Path, task_dir: str, n_val: int, n_test: int) -> list[tuple[str, str, str, str]]:
    names = _nifti_names(root / task_dir / "imagesTr")
    cases = [n[: -len(".nii.gz")] for n in names]
    split = _shuffled_split(cases, n_val, n_test)
    return [(c, f"{task_dir}/imagesTr/{c}.nii.gz", f"{task_dir}/labelsTr/{c}.nii.gz", split[c]) for c in cases]


def build_totalseg(root: Path, meta: Path, n_val: int | None = None) -> list[tuple[str, str, str, str]]:
    with meta.open(encoding="utf-8-sig") as f:
        official = {r["image_id"]: r["split"] for r in csv.DictReader(f, delimiter=";")}
    missing = [c for c in official if not (root / c / "labels_15.nii.gz").is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} cases have no labels_15.nii.gz under {root} (first: {missing[:3]})")
    train = sorted(c for c, s in official.items() if s == "train")
    test = sorted(c for c, s in official.items() if s == "test")
    if len(train) + len(test) != len(official):
        raise ValueError(f"{meta}: unexpected split values {set(official.values())}")
    n_val = len(test) if n_val is None else n_val
    carve = _shuffled_split(train, n_val=n_val, n_test=0)
    split = {**carve, **{c: "test" for c in test}}
    return [(c, f"{c}/ct.nii.gz", f"{c}/labels_15.nii.gz", split[c]) for c in sorted(split)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--amos22", type=Path, help="AMOS22 root containing imagesTr/ labelsTr/ imagesVa/ labelsVa/")
    ap.add_argument("--kits23", type=Path, help="KiTS23 'dataset' dir with case_XXXXX/")
    ap.add_argument("--msd", type=Path, help="MSD root containing Task03_Liver/ and Task07_Pancreas/")
    ap.add_argument("--totalseg", type=Path, help="TotalSegmentator label-map root (from totalseg_labelmaps.py)")
    ap.add_argument("--totalseg-meta", type=Path, help="TotalSegmentator meta.csv (official train/test split)")
    ap.add_argument("--totalseg-val", type=int, default=None, help="validation cases carved from train (default: size of test)")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    args = ap.parse_args()
    if args.amos22:
        _write("amos22", build_amos22(args.amos22), args.out)
    if args.kits23:
        _write("kits23", build_kits23(args.kits23), args.out)
    if args.msd:
        _write("lits", build_msd(args.msd, "Task03_Liver", n_val=20, n_test=20), args.out)
        pancreas = _nifti_names(args.msd / "Task07_Pancreas" / "imagesTr")
        n = len(pancreas)
        _write("msd_pancreas", build_msd(args.msd, "Task07_Pancreas", round(0.15 * n), round(0.15 * n)), args.out)
    if args.totalseg:
        if not args.totalseg_meta:
            ap.error("--totalseg needs --totalseg-meta")
        _write("totalseg", build_totalseg(args.totalseg, args.totalseg_meta, args.totalseg_val), args.out)


if __name__ == "__main__":
    main()
