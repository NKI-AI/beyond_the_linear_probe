#!/usr/bin/env python3
"""Train generated configs one after the other on one GPU, with the same arguments and run folders as the SLURM jobs.

    python experiments/run.py experiments/classification/fdg/tapct/joint/lora_lin/config.yaml
    python experiments/run.py experiments/segmentation/kits23 --only 'tapct/joint/(lin|lora_lin|fullft_lin)/'
    python experiments/run.py experiments/classification --dry-run            # print the commands, run nothing

Arguments are config files or folders (searched for ``*.yaml``); ``--only`` keeps the configs whose path matches a
regular expression. For each config the run folder is ``<FM_SAVE_ROOT>/<dataset>/<backbone>/<mode>/<method>/<name>``
(segmentation under ``<FM_SAVE_ROOT>/seg/``), where ``<name>`` is ``config`` for one model for all labels and the label
or structure otherwise, as in ``../analysis/README.md``.

* A run whose last checkpoint exists is skipped; a run with a periodic checkpoint is resumed from it.
* The seed repeats (modes ``joint_s43``, ``joint_s44``) get the seed from the ``# seed: N`` line of their config.
* A config with an ``eval/`` copy next to it (TotalSegmentator) validates on the selection split only while training;
  afterwards ``segmentation/evaluate_checkpoint.py`` evaluates the selected checkpoint on the selection and held-out
  splits.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
TASK_DIRS = {"classification": "", "segmentation": "seg"}


def load_site_env(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in path.read_text().splitlines():
        line = raw.split(" #", 1)[0].strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        out[key.strip()] = value.strip().strip("'\"")
    return out


def find_configs(paths: list[Path], only: str | None) -> list[Path]:
    found: list[Path] = []
    for p in paths:
        p = p.resolve()
        cands = sorted(p.rglob("*.yaml")) if p.is_dir() else [p]
        found += [c for c in cands if c.parent.name != "eval"]
    if only:
        found = [c for c in found if re.search(only, c.as_posix())]
    return list(dict.fromkeys(found))


def run_folder(config: Path, save_root: Path) -> tuple[Path, str]:
    """(save dir, experiment name) of a config, as the SLURM jobs lay them out."""
    for task, sub in TASK_DIRS.items():
        root = HERE / task
        if root in config.parents:
            stem = config.relative_to(root).with_suffix("")
            name = stem.name
            save = stem.parent if name == "config" else stem
            return (save_root / sub / save if sub else save_root / save), name
    raise ValueError(f"{config} is not under {HERE}/classification or {HERE}/segmentation")


def yaml_value(config: Path, pattern: str) -> str | None:
    m = re.search(pattern, config.read_text(), re.M)
    return m.group(1) if m else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", type=Path, help="config files or folders")
    ap.add_argument("--only", default=None, help="regular expression on the config path")
    ap.add_argument("--env", type=Path, default=HERE / "paths.env", help="site paths file (default: paths.env)")
    ap.add_argument("--save-root", type=Path, default=None, help="run root (default: FM_SAVE_ROOT of --env)")
    ap.add_argument("--dry-run", action="store_true", help="print the commands and run nothing")
    args = ap.parse_args()

    save_root = args.save_root
    if save_root is None:
        save_root = Path(load_site_env(args.env)["FM_SAVE_ROOT"]) if args.env.exists() else None
    if save_root is None:
        sys.exit(f"no run root: pass --save-root or set FM_SAVE_ROOT in {args.env}")

    configs = find_configs(args.paths, args.only)
    print(f"{len(configs)} config(s)")
    failed = []
    for config in configs:
        save, name = run_folder(config, save_root)
        exp = save / name
        last = yaml_value(config, r"^\s+num_iterations:\s*(\d+)")
        done = (exp / "checkpoints" / f"model_{last}.pt").exists()
        cmd = [sys.executable, str(PROJECT / "ctfm" / "train.py"), "--config", str(config), "--save-dir", str(save),
               "--experiment-name", name, "--device", "cuda", "--precision", "bf16-mixed",
               "--strategy", "ddp_find_unused_parameters_true", "--num-devices", "1", "--num-nodes", "1"]
        seed = yaml_value(config, r"^# seed: (\d+)")
        if seed:
            cmd += ["--seed", seed]
        if (exp / "checkpoints" / "last_checkpoint.txt").exists():
            cmd += ["--resume-training"]
        steps = [] if done else [cmd]
        eval_cfg = config.parent / "eval" / config.name
        if eval_cfg.exists() and not (exp / "test_eval_done.txt").exists():
            steps.append([sys.executable, str(HERE / "segmentation" / "evaluate_checkpoint.py"), "--yaml", str(eval_cfg),
                          "--exp", str(exp), "--scratch", str(save / ".test_eval"), "--force", "--tol", "5e-3"])
        print(f"\n== {config.relative_to(HERE)} -> {exp}" + (" (trained)" if done else ""))
        for step in steps:
            print(" ".join(step))
            if args.dry_run:
                continue
            save.mkdir(parents=True, exist_ok=True)
            log = exp / "test_eval.log" if "evaluate_checkpoint" in step[1] else None
            env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(PROJECT), os.environ.get("PYTHONPATH")]))}
            res = subprocess.run(step, cwd=PROJECT, env=env, text=True, capture_output=log is not None)
            if log is not None:
                log.write_text(res.stdout + res.stderr)
                print(res.stdout[-2000:], end="")
                if res.returncode == 0:
                    (exp / "test_eval_done.txt").write_text((res.stdout.strip().splitlines() or [""])[-1] + "\n")
                    shutil.rmtree(save / ".test_eval", ignore_errors=True)
            if res.returncode != 0:
                failed.append(config)
                break
    if failed:
        sys.exit("stopped with an error: " + ", ".join(str(c.relative_to(HERE)) for c in failed))


if __name__ == "__main__":
    main()
