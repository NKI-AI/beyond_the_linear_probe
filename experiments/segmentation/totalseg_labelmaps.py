#!/usr/bin/env python3
"""Merge the per-structure TotalSegmentator masks of each case into two uint8 label maps.

    python totalseg_labelmaps.py --src /path/to/TotalSegmentator \
        --dst <output root> [--shard 0 --num-shards 20]

The experiments read <case>/ct.nii.gz and the merged label map of each case from FM_DATA_TOTALSEG (paths.env); write the
label maps into the dataset folder itself (--dst = --src) or point FM_DATA_TOTALSEG at --dst with ct.nii.gz linked in.

Input  ``<src>/<case>/ct.nii.gz`` and ``<src>/<case>/segmentations/<structure>.nii.gz`` (binary, same grid as the CT).
Output per case, with the CT affine and header:

* ``labels_117.nii.gz``: all 117 structures, value = 1 + index of the structure in alphabetical order;
* ``labels_49.nii.gz``: the 49 classes of the TAP-CT paper (background + 48 merged structures, Table 8 order),
  derived from ``labels_117`` with a lookup table, so the two maps agree voxel by voxel;
* ``labels_15.nii.gz``: the 15 structures the experiments use (background 0), derived from ``labels_49`` by lookup;
* ``ct.nii.gz``: symlink to the source CT (skipped when ``--dst`` is the source folder itself).

plus ``<dst>/label_map_{117,49,15}.json`` and ``<dst>/stats/shard_XX.csv`` (one row per case).
Class definitions live in ``totalseg_classes.py``.

The source masks overlap on a small fraction of voxels (about 0.1-0.7 % of foreground, mostly thin boundaries
between neighbours). An overlapping voxel goes to the structure with the smaller volume in that case, so small and
nested structures are not erased by the larger structure around them; the stats file records, per case, the voxels
each structure lost to such overlaps. Overlaps inside one TAP-CT class (e.g. two lung lobes) cost nothing in
``labels_49``.

Cases with both maps are skipped, so a shard can be resubmitted after a failure. A case converted by the first
version of this script (``labels.nii.gz`` = the 117-structure map) is upgraded in place: the file is renamed to
``labels_117.nii.gz`` and ``labels_49.nii.gz`` is derived from it.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from totalseg_classes import SOURCES_117, VALUE_15, VALUE_49, VALUE_117, lut_49_to_15, lut_117_to_49  # noqa: E402

LUT_49 = np.asarray(lut_117_to_49(), dtype=np.uint8)
LUT_15 = np.asarray(lut_49_to_15(), dtype=np.uint8)


def _corner_shift_mm(a: np.ndarray, b: np.ndarray, shape: tuple[int, ...]) -> float:
    """Largest distance (mm) between the world positions two affines give the corners of a volume. The source
    affines of oblique scans differ in float32 rounding (about 1e-4 in the rotation terms), which moves no voxel
    by more than a small fraction of a voxel (largest on long oblique scans); a real grid mismatch moves them by voxels."""
    corners = np.array([[i, j, k, 1.0] for i in (0, shape[0] - 1) for j in (0, shape[1] - 1) for k in (0, shape[2] - 1)])
    return float(np.abs((a - b) @ corners.T)[:3].max())


def structure_names(src: Path, case: str) -> list[str]:
    return sorted(p.name[: -len(".nii.gz")] for p in (src / case / "segmentations").iterdir() if p.name.endswith(".nii.gz"))


def _save_verified(labels: np.ndarray, ref: nib.Nifti1Image, path: Path) -> None:
    """Write a uint8 label map with the reference affine/header through a temporary file, and only move it into
    place once it reads back identically."""
    tmp = path.with_name(path.name.replace(".nii.gz", ".tmp.nii.gz"))
    img = nib.Nifti1Image(labels, ref.affine, ref.header)
    img.set_data_dtype(np.uint8)
    nib.save(img, tmp)
    back = nib.load(tmp)
    if back.shape != labels.shape or not np.array_equal(np.asarray(back.dataobj), labels):
        raise RuntimeError(f"{path}: written label map does not read back identically")
    os.replace(tmp, path)


def write_49(out_dir: Path, labels_117: np.ndarray, ref: nib.Nifti1Image) -> None:
    """labels_49 (TAP-CT classes) and labels_15 (the experiments' merge), both derived from labels_117 by lookup."""
    labels_49 = LUT_49[labels_117]
    if not (out_dir / "labels_49.nii.gz").is_file():
        _save_verified(labels_49, ref, out_dir / "labels_49.nii.gz")
    if not (out_dir / "labels_15.nii.gz").is_file():
        _save_verified(LUT_15[labels_49], ref, out_dir / "labels_15.nii.gz")


def merge_case(src: Path, dst: Path, case: str, names: list[str]) -> dict:
    ct = nib.load(src / case / "ct.nii.gz")
    masks: dict[str, np.ndarray] = {}
    for name in names:
        im = nib.load(src / case / "segmentations" / f"{name}.nii.gz")
        # a quarter voxel: oblique long scans reach ~0.15 voxel from float32 rounding alone; a wrong grid moves voxels
        if im.shape != ct.shape or _corner_shift_mm(im.affine, ct.affine, ct.shape) > 0.25 * min(ct.header.get_zooms()[:3]):
            raise ValueError(f"{case}/{name}: mask grid differs from the CT")
        m = np.asarray(im.dataobj) > 0
        if m.any():
            masks[name] = m
    labels = np.zeros(ct.shape, dtype=np.uint8)
    # largest first, so a smaller structure written later keeps the voxels it shares with a larger one
    for name in sorted(masks, key=lambda n: int(masks[n].sum()), reverse=True):
        labels[masks[name]] = VALUE_117[name]
    lost = {n: int((masks[n] & (labels != VALUE_117[n])).sum()) for n in masks}
    overlap = int((sum(m.astype(np.uint8) for m in masks.values()) > 1).sum()) if masks else 0

    out_dir = dst / case
    out_dir.mkdir(parents=True, exist_ok=True)
    _save_verified(labels, ct, out_dir / "labels_117.nii.gz")
    write_49(out_dir, labels, ct)
    link = out_dir / "ct.nii.gz"
    if not link.exists() and not link.is_symlink():
        link.symlink_to(src / case / "ct.nii.gz")
    return {
        "case": case,
        "present": len(masks),
        "fg_voxels": int((labels > 0).sum()),
        "overlap_voxels": overlap,
        "lost": json.dumps({k: v for k, v in lost.items() if v}),
    }


def upgrade_case(dst: Path, case: str) -> None:
    """First-version output (labels.nii.gz = 117-structure map) -> labels_117.nii.gz + labels_49.nii.gz."""
    out_dir = dst / case
    legacy, l117 = out_dir / "labels.nii.gz", out_dir / "labels_117.nii.gz"
    if legacy.is_file() and not l117.is_file():
        os.replace(legacy, l117)
    if not ((out_dir / "labels_49.nii.gz").is_file() and (out_dir / "labels_15.nii.gz").is_file()):
        img = nib.load(l117)
        write_49(out_dir, np.asarray(img.dataobj).astype(np.uint8), img)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()

    cases = sorted(p.name for p in args.src.iterdir() if p.is_dir() and (p / "ct.nii.gz").is_file())
    if structure_names(args.src, cases[0]) != SOURCES_117:
        raise ValueError(f"{cases[0]}: structure set differs from totalseg_classes.SOURCES_117")
    args.dst.mkdir(parents=True, exist_ok=True)
    (args.dst / "stats").mkdir(exist_ok=True)
    for name, mapping in (("label_map_117.json", VALUE_117), ("label_map_49.json", {"background": 0, **VALUE_49}),
                          ("label_map_15.json", {"background": 0, **VALUE_15})):
        path = args.dst / name
        if not path.exists():
            path.write_text(json.dumps(mapping, indent=1) + "\n")
    legacy_map = args.dst / "label_map.json"
    if legacy_map.exists() and json.loads(legacy_map.read_text()) == VALUE_117:
        legacy_map.unlink()  # superseded by label_map_117.json (same content)

    mine = cases[args.shard :: args.num_shards]
    stats_path = args.dst / "stats" / f"shard_{args.shard:02d}.csv"
    new_file = not stats_path.exists()
    with stats_path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["case", "present", "fg_voxels", "overlap_voxels", "lost"])
        if new_file:
            w.writeheader()
        for i, case in enumerate(mine):
            out_dir = args.dst / case
            if all((out_dir / f"labels_{n}.nii.gz").is_file() for n in (117, 49, 15)):
                continue
            if (out_dir / "labels.nii.gz").is_file() or (out_dir / "labels_117.nii.gz").is_file():
                upgrade_case(args.dst, case)
                print(f"[{i + 1}/{len(mine)}] {case} upgraded (labels_49 / labels_15 derived from labels_117)", flush=True)
                continue
            if structure_names(args.src, case) != SOURCES_117:
                raise ValueError(f"{case}: structure set differs from totalseg_classes.SOURCES_117")
            row = merge_case(args.src, args.dst, case, SOURCES_117)
            w.writerow(row)
            f.flush()
            print(f"[{i + 1}/{len(mine)}] {case} present={row['present']} overlap={row['overlap_voxels']}", flush=True)
    print(f"shard {args.shard}: done ({len(mine)} cases)", file=sys.stderr)


if __name__ == "__main__":
    main()
