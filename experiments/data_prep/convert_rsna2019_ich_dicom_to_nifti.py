#!/usr/bin/env python3
"""Convert RSNA-2019 ICH DICOM series to per-series NIfTI volumes.

The experiments read one NIfTI volume per series; the Kaggle release ships DICOMs. The
patient tables reference series by anonymised ``study_uid``/``series_uid``,
which are only recoverable from the DICOM headers, so:

  1. ``scan``    read every header once (parallel) → ``index.csv``
  2. ``convert`` for every series in the given tables: sort slices along the
     slice normal, apply rescale slope/intercept, write int16 HU as
     ``<out-root>/train/<study_uid>/<series_uid>/ct_scan.nii.gz`` with a proper
     affine (array stored as (X, Y, Z) like the other NIfTI cohorts).

Needs ``pydicom``, ``nibabel`` and ``numpy`` (``pip install -e ".[data]"`` adds pydicom).

    python convert_rsna2019_ich_dicom_to_nifti.py scan    --dicom-dir .../stage_2_train --index index.csv --workers 32
    python convert_rsna2019_ich_dicom_to_nifti.py convert --index index.csv --tables a.csv b.csv --out-root .../niftis --workers 32
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")  # pydicom complains about the anonymised (non-numeric) UIDs

INDEX_FIELDS = [
    "sop", "patient", "study", "series", "path", "ipp0", "ipp1", "ipp2",
    "iop0", "iop1", "iop2", "iop3", "iop4", "iop5", "ps_row", "ps_col", "slope", "intercept", "rows", "cols",
]
TAGS = [
    "PatientID", "StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID", "ImagePositionPatient",
    "ImageOrientationPatient", "PixelSpacing", "RescaleSlope", "RescaleIntercept", "Rows", "Columns",
]


def _read_header(path: str) -> dict[str, str] | None:
    import pydicom

    try:
        ds = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=TAGS)
        ipp = [float(x) for x in ds.ImagePositionPatient]
        iop = [float(x) for x in ds.ImageOrientationPatient]
        ps = [float(x) for x in ds.PixelSpacing]
        return {
            "sop": str(ds.SOPInstanceUID), "patient": str(getattr(ds, "PatientID", "")),
            "study": str(ds.StudyInstanceUID), "series": str(ds.SeriesInstanceUID), "path": path,
            "ipp0": ipp[0], "ipp1": ipp[1], "ipp2": ipp[2],
            "iop0": iop[0], "iop1": iop[1], "iop2": iop[2], "iop3": iop[3], "iop4": iop[4], "iop5": iop[5],
            "ps_row": ps[0], "ps_col": ps[1],
            "slope": float(getattr(ds, "RescaleSlope", 1.0)), "intercept": float(getattr(ds, "RescaleIntercept", 0.0)),
            "rows": int(ds.Rows), "cols": int(ds.Columns),
        }
    except Exception as e:  # noqa: BLE001 — record and move on
        sys.stderr.write(f"header failed {path}: {e}\n")
        return None


def cmd_scan(args: argparse.Namespace) -> None:
    files = sorted(os.path.join(args.dicom_dir, f) for f in os.listdir(args.dicom_dir) if f.endswith(".dcm"))
    if args.max_files:
        files = files[: args.max_files]
    print(f"scanning {len(files)} DICOM headers with {args.workers} workers", flush=True)
    n_ok = 0
    with open(args.index, "w", newline="") as f, ProcessPoolExecutor(max_workers=args.workers) as pool:
        w = csv.DictWriter(f, fieldnames=INDEX_FIELDS)
        w.writeheader()
        for i, rec in enumerate(pool.map(_read_header, files, chunksize=256)):
            if rec is not None:
                w.writerow(rec)
                n_ok += 1
            if (i + 1) % 50000 == 0:
                print(f"  {i + 1}/{len(files)}", flush=True)
    print(f"index written: {args.index} ({n_ok} headers)")


def _convert_series(job: tuple[str, list[dict[str, str]], str]) -> tuple[str, int, str]:
    import nibabel as nib
    import pydicom

    series, rows, out_path = job
    out = Path(out_path)
    if out.is_file():
        return series, len(rows), "exists"
    try:
        iop = np.array([float(rows[0][f"iop{i}"]) for i in range(6)])
        row_dir, col_dir = iop[:3], iop[3:]
        normal = np.cross(row_dir, col_dir)
        positions = np.array([[float(r["ipp0"]), float(r["ipp1"]), float(r["ipp2"])] for r in rows])
        proj = positions @ normal
        order = np.argsort(proj, kind="mergesort")
        rows = [rows[i] for i in order]
        positions = positions[order]
        slices = []
        for r in rows:
            ds = pydicom.dcmread(r["path"])
            arr = ds.pixel_array.astype(np.float32) * float(r["slope"]) + float(r["intercept"])
            slices.append(np.clip(np.rint(arr), -32768, 32767).astype(np.int16))
        vol = np.stack(slices, axis=-1)  # (rows=Y, cols=X, Z)
        vol = np.ascontiguousarray(vol.transpose(1, 0, 2))  # (X, Y, Z)
        ps_row, ps_col = float(rows[0]["ps_row"]), float(rows[0]["ps_col"])
        if len(rows) > 1:
            step = (positions[-1] - positions[0]) / (len(rows) - 1)
            dz = float(np.linalg.norm(step))
            slice_dir = step / dz if dz > 0 else normal
        else:
            dz, slice_dir = 5.0, normal
        affine_lps = np.eye(4)
        affine_lps[:3, 0] = row_dir * ps_col  # x index steps along the row direction
        affine_lps[:3, 1] = col_dir * ps_row  # y index steps along the column direction
        affine_lps[:3, 2] = slice_dir * dz
        affine_lps[:3, 3] = positions[0]
        affine_ras = np.diag([-1.0, -1.0, 1.0, 1.0]) @ affine_lps
        img = nib.Nifti1Image(vol, affine_ras)
        img.header.set_zooms((ps_col, ps_row, dz))
        img.header.set_data_dtype(np.int16)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp.nii.gz")
        nib.save(img, str(tmp))
        os.replace(tmp, out)
        return series, len(rows), "ok"
    except Exception as e:  # noqa: BLE001
        return series, len(rows), f"error: {e}"


def cmd_convert(args: argparse.Namespace) -> None:
    needed: dict[str, tuple[str, int]] = {}  # series_uid → (study_uid, n_slices)
    for table in args.tables:
        with open(table, newline="") as f:
            for r in csv.DictReader(f):
                needed[r["series_uid"]] = (r["study_uid"], int(float(r.get("n_slices", 0) or 0)))
    print(f"{len(needed)} series needed from {len(args.tables)} table(s)")
    by_series: dict[str, list[dict[str, str]]] = {}
    with open(args.index, newline="") as f:
        for r in csv.DictReader(f):
            if r["series"] in needed:
                by_series.setdefault(r["series"], []).append(r)
    missing = [s for s in needed if s not in by_series]
    print(f"{len(by_series)} series found in index; {len(missing)} missing (e.g. {missing[:3]})")
    jobs = []
    for series, rows in by_series.items():
        study, n_expected = needed[series]
        if any(r["study"] != study for r in rows):
            print(f"warning: study mismatch for series {series}")
        if n_expected and len(rows) != n_expected:
            print(f"warning: {series} has {len(rows)} slices, table says {n_expected}")
        jobs.append((series, rows, str(Path(args.out_root) / "train" / study / series / "ct_scan.nii.gz")))
    if args.max_series:
        jobs = jobs[: args.max_series]
    print(f"converting {len(jobs)} series with {args.workers} workers", flush=True)
    stats: dict[str, int] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (series, n, status) in enumerate(pool.map(_convert_series, jobs, chunksize=4)):
            key = status.split(":", 1)[0]
            stats[key] = stats.get(key, 0) + 1
            if key == "error":
                print(f"  {series}: {status}")
            if (i + 1) % 500 == 0:
                print(f"  {i + 1}/{len(jobs)} {stats}", flush=True)
    print("done", stats)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan")
    s.add_argument("--dicom-dir", required=True)
    s.add_argument("--index", required=True)
    s.add_argument("--workers", type=int, default=16)
    s.add_argument("--max-files", type=int, default=0)
    s.set_defaults(func=cmd_scan)
    c = sub.add_parser("convert")
    c.add_argument("--index", required=True)
    c.add_argument("--tables", nargs="+", required=True)
    c.add_argument("--out-root", required=True)
    c.add_argument("--workers", type=int, default=16)
    c.add_argument("--max-series", type=int, default=0)
    c.set_defaults(func=cmd_convert)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
