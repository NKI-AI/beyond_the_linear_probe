#!/usr/bin/env python3
"""Report which paths.env assets exist on this machine.

    python experiments/data_prep/check_assets.py [--env experiments/paths.env]

Exit status is 1 when a required key is missing or a set path does not exist.
Unset data keys are reported but allowed (generate.py skips those datasets).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "classification"))
from generate import DEFAULT_ENV, load_site_env  # noqa: E402

SITE_REQUIRED = ("FM_PROJECT", "FM_SAVE_ROOT", "FM_CONDA_SH", "FM_CONDA_ENV", "FM_SLURM_ACCOUNT", "FM_SLURM_PARTITIONS")

# key → files/dirs that must exist under the data root (any one of the alternatives in a tuple)
DATA_LAYOUT = {
    "FM_DATA_AMOS": (("images",), ("labels",)),
    "FM_DATA_COVID": (("images",), ("labels",)),
    "FM_DATA_LUNA": (("images",), ("labels",)),
    "FM_DATA_FDG": (("cls_labels.csv",),),
    "FM_DATA_RSNA2022": (("images",), ("labels.csv",)),
    "FM_DATA_RSNA2023": (("niftis",), ("labels.csv",)),
    "FM_DATA_RSNA2019_ICH": (("patient_table_stratified_5k.csv",),),
    "FM_DATA_AMOS22": (("imagesTr",), ("labelsTr",), ("imagesVa",), ("labelsVa",)),
    "FM_DATA_KITS23": (("case_00000",),),
    "FM_DATA_MSD": (("Task03_Liver",), ("Task07_Pancreas",)),
    "FM_DATA_TOTALSEG": (("s0000/labels_15.nii.gz",),),
}
WEIGHT_KEYS = ("FM_JOLIA_WEIGHTS",)
PATH_KEYS = ("FM_PROJECT", "FM_CONDA_SH")  # must exist; FM_SAVE_ROOT is created by the jobs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--env", type=Path, default=DEFAULT_ENV)
    args = ap.parse_args()
    env = load_site_env(args.env)
    bad = 0

    print("=== required ===")
    for key in SITE_REQUIRED + ("FM_SLURM_CPUS", "FM_SLURM_MEM"):
        val = env.get(key, "")
        if not val or val.startswith("/path/to"):
            required = key in SITE_REQUIRED
            print(f"{'MISSING' if required else 'default':8s} {key}")
            bad += int(required)
        elif key in PATH_KEYS and not Path(val).exists():
            print(f"MISSING  {key}={val} (path does not exist)")
            bad += 1
        else:
            print(f"OK       {key}={val}")

    print("\n=== data roots (unset = cohort skipped) ===")
    for key, layout in DATA_LAYOUT.items():
        val = env.get(key, "")
        if not val or val.startswith("/path/to"):
            print(f"unset    {key}")
            continue
        root = Path(val)
        missing = [alts[0] for alts in layout if not any((root / a).exists() for a in alts)]
        if not root.is_dir():
            print(f"MISSING  {key}={val} (not a directory)")
            bad += 1
        elif missing:
            print(f"BAD      {key}={val} (missing {', '.join(missing)})")
            bad += 1
        else:
            print(f"OK       {key}={val}")

    print("\n=== weights (unset = the configs use raidium/Jolia from Hugging Face; TAP-CT and SPECTRE always come from Hugging Face) ===")
    for key in WEIGHT_KEYS:
        val = env.get(key, "")
        if not val or val.startswith("/path/to"):
            print(f"unset    {key}")
        elif not Path(val).exists():
            print(f"MISSING  {key}={val}")
            bad += 1
        else:
            print(f"OK       {key}={val}")
    print(f"\n{bad} problem(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
