#!/usr/bin/env python3
"""Recompute the numbers of the paper from finished run folders (CPU only; numpy, pandas, scipy).

    python analysis/paper_numbers.py --runs <run root> --out <output folder>

README.md in this folder describes the run layout, the statistics and the columns of every output file.
"""
from __future__ import annotations

import argparse
import itertools
import re
import zlib
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

BACKBONES = ["tapct", "spectre", "jolia"]
_AMOS = ["adrenal_hyperplasia", "ascites", "atherosclerosis", "cholecystitis", "colorectal_cancer", "fatty_liver", "gallstone",
         "hydronephrosis", "kidney_stone", "liver_calcifications", "liver_cyst", "liver_lesion", "lymphadenopathy", "renal_cyst",
         "splenomegaly"]
# labels and structures of every dataset, in the order of task_index / class_index of the per-case files
LABELS = {
    "cls": {"amos_covid_luna": [f"amos:{x}" for x in _AMOS] + ["covid_ct:covid", "luna25:lung_nodule_malignancy"],
            "fdg": ["NEGATIVE", "MELANOMA", "LUNG_CANCER", "LYMPHOMA"],
            "rsna2022": ["patient_overall", "C1", "C2", "C3", "C4", "C5", "C6", "C7"],
            "rsna2023": ["any_injury", "kidney_injury", "liver_injury", "spleen_injury"],
            "rsna2019_ich": ["any", "epidural", "intraparenchymal", "intraventricular", "subarachnoid", "subdural"]},
    "seg": {"amos22": ["spleen", "right_kidney", "left_kidney", "gallbladder", "esophagus", "liver", "stomach", "aorta", "postcava",
                       "pancreas", "right_adrenal", "left_adrenal", "duodenum", "bladder", "prostate_uterus"],
            "kits23": ["kidney", "tumor", "cyst"],
            "lits": ["liver", "tumor"],
            "msd_pancreas": ["pancreas", "tumor"],
            "totalseg": ["lungs_airway", "heart", "arteries", "veins", "liver", "spleen", "pancreas", "kidneys", "gi_tract",
                         "bladder_prostate", "glands", "brain_spinal_cord", "spine", "other_bones", "muscles"]},
}
HEAD = {"cls": "attn", "seg": "dec"}                                           # expressive head on the frozen encoder
ADAPTED = {"cls": ["lora", "attnft", "fullft"], "seg": ["lora", "fullft"]}     # encoder adapted beneath the expressive head
LINEAR = {"cls": ["lora_lin", "attnft_lin", "fullft_lin"], "seg": ["lora_lin", "fullft_lin"]}   # ... beneath the linear head
SEEDED = {"cls": ["lin", "lora", "attnft", "fullft"], "seg": ["dec", "lora", "fullft"]}       # models repeated with seeds 43 and 44
FULLFT_SETTINGS = ["fullft_lowlr", "fullft_llrd", "fullft_accum"]              # alternative settings of full fine-tuning
ATTN_RATES = {"attn_lr3e5": 3e-5, "attn": 1e-4, "attn_lr3e4": 3e-4, "attn_lr1e3": 1e-3}   # learning rates of the attentive probe
LONG = ("amos22", "totalseg")       # 15 structures: the all-label model trains for 24 000 steps (mode folder joint_lm)
NO_LINEAR_SEG = ("jolia",)          # backbones whose segmentation models with the linear head are not part of the paper
MODES = ("pertask", "joint")
PAIR_METHODS = {t: ["lin", HEAD[t]] + ADAPTED[t] + LINEAR[t] for t in LABELS}
N_BOOT, SEED = 4000, 20261209
KEYS = ["task", "backbone", "dataset"]


# ------------------------------------------------------------------------------------------------ run folders
def plan(task: str, dataset: str, folder: str):
    """(mode, seed, methods) of the paper for one mode folder of a dataset; None for a folder the paper does not use."""
    if folder in ("joint_s43", "joint_s44"):
        return "joint", int(folder[-2:]), SEEDED[task]
    if folder == "pertask":
        return "pertask", 42, [HEAD[task], "lora"] + (["fullft"] if dataset in LONG else [])
    if folder == "pertask_cm" and dataset in LONG:
        return "pertask_cm", 42, [HEAD[task], "lora", "fullft"]
    if folder == ("joint_lm" if dataset in LONG else "joint"):
        extra = FULLFT_SETTINGS + [m for m in ATTN_RATES if m != "attn"] if task == "cls" else []
        return "joint", 42, ["lin", HEAD[task]] + ADAPTED[task] + LINEAR[task] + extra
    return None


def find_runs(root: Path) -> list[dict]:
    """Run folders of the paper under root: <dataset>/<backbone>/<mode>/<method>/config (all-label model) or
    .../<method>/<label>/<label> (one model per label); segmentation datasets sit under seg/."""
    runs = []
    for task, sets in LABELS.items():
        for dataset, names in sets.items():
            for backbone in BACKBONES:
                base = root / ("seg" if task == "seg" else "") / dataset / backbone
                for folder in (sorted(p.name for p in base.iterdir()) if base.is_dir() else []):
                    use = plan(task, dataset, folder)
                    for method in (use[2] if use else []):
                        if task == "seg" and backbone in NO_LINEAR_SEG and method.endswith("lin"):
                            continue
                        d = base / folder / method
                        if use[0] == "joint":
                            found = [("all", d / "config", names)]
                        else:   # classification folders carry the label name without its source prefix
                            found = [(n, d / n.split(":")[-1] / n.split(":")[-1], [n]) for n in names]
                        runs += [dict(task=task, backbone=backbone, dataset=dataset, mode=use[0], method=method, seed=use[1],
                                      label=label, path=str(path), names=nm) for label, path, nm in found if path.is_dir()]
    return runs


def parse(file: Path, task: str, names: list[str]) -> dict:
    """Per-case arrays of one validation: label -> split -> (case ids, reference label, probability) in classification
    and (case ids, Dice, counted) in segmentation. Split `val` is the selection split and `test` the held-out split."""
    df = pd.read_csv(file)
    index = df["task_index" if task == "cls" else "class_index"].fillna(0).astype(int).rename("index")
    out: dict = {}
    for (i, split), g in df.groupby([index, "split"], sort=True):
        if i >= len(names):
            continue
        ids = g.case_id.astype(str).to_numpy()
        if task == "cls":
            arrays = (ids, g.label.astype(float).astype(np.int8).to_numpy(), g.probability.astype(np.float64).to_numpy())
        else:
            arrays = (ids, g.dice.astype(np.float64).to_numpy(), g.valid.astype(int).to_numpy() == 1)
        out.setdefault(names[i], {})[split] = arrays
    return out


def metric(task: str, a: tuple) -> float:
    """AUROC of a label (Mann-Whitney with midranks, so ties count one half) or Dice of a structure (mean over the
    counted cases) on one split; NaN when the split has one class only or no counted case."""
    if task == "seg":
        return float(a[1][a[2]].mean()) if a[2].any() else float("nan")
    y, p = a[1], a[2]
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float(((rankdata(p) * y).sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def reached_end(path: Path) -> bool:
    """False when the records of a run show that training stopped before its planned number of iterations."""
    last = path / "checkpoints" / "last_checkpoint.txt"
    logs = sorted((path / "logs").glob("log_*.txt"))
    done = re.search(r"model_(\d+)\.pt", last.read_text()) if last.is_file() else None
    planned = None
    if logs:
        with logs[0].open(errors="replace") as f:
            planned = next((m for m in (re.match(r"\s+num_iterations:\s*(\d+)\s*$", ln) for ln in itertools.islice(f, 400)) if m), None)
    return not (done and planned) or int(done.group(1)) >= int(planned.group(1))


def read_run(args: tuple) -> dict:
    """Selected iteration of a run and its per-case arrays at that iteration. `note` says why a run folder is not used."""
    run, check = args
    task, path = run["task"], Path(run["path"])
    name, file = ("auroc", "logits.csv") if task == "cls" else ("dice", "dice.csv")
    out = dict(run, note="", data={})
    record = path / "checkpoints" / "best" / f"best_val_metric_val_{name}.txt"
    if not record.is_file():
        return dict(out, note="no record of the selected iteration")
    text = record.read_text()
    out["selected_iteration"] = step = int(re.search(r"iteration:\s*(\d+)", text).group(1))
    out["recorded_selection_value"] = float(re.search(r"best_value:\s*(\S+)", text).group(1))
    case_file = path / "val_case_metrics" / f"iter_{step:06d}" / file
    if not case_file.is_file():
        return dict(out, note="no per-case file at the selected iteration")
    data = parse(case_file, task, run["names"])
    if not any("test" in splits for splits in data.values()):
        return dict(out, note="no held-out cases at the selected iteration")
    if not reached_end(path):
        return dict(out, note="training stopped before its planned number of iterations")
    if check:   # selection metric of every validation that was kept: the selected iteration is the first with the best value
        vals = {}
        for f in sorted((path / "val_case_metrics").glob(f"iter_*/{file}")):
            v = [metric(task, s["val"]) for s in parse(f, task, run["names"]).values() if "val" in s]
            vals[int(f.parent.name[5:])] = np.nanmean(v) if np.isfinite(v).any() else -np.inf
        out["validations"] = len(vals)
        out["first_best_iteration"] = min(s for s, v in vals.items() if v >= max(vals.values()) - 1e-9)
    return dict(out, data=data)


def label_rows(run: dict) -> list[dict]:
    """Selection and held-out value of every label of a run. A classification label needs both classes in both splits."""
    rows = []
    for label, splits in run["data"].items():
        if "test" not in splits:
            continue
        sel = metric(run["task"], splits["val"]) if "val" in splits else float("nan")
        held = metric(run["task"], splits["test"])
        if run["task"] == "cls" and (np.isnan(sel) or np.isnan(held)):
            continue
        n = [int(splits[s][2].sum()) if run["task"] == "seg" else len(splits[s][0]) for s in ("val", "test") if s in splits]
        rows.append({**{k: run[k] for k in KEYS + ["mode", "method", "seed"]}, "label": label,
                     "selected_iteration": run["selected_iteration"], "n_selection": n[0] if len(n) == 2 else 0, "n_heldout": n[-1],
                     "selection": sel, "heldout": held,
                     "heldout_probability_sd": float(splits["test"][2].std()) if run["task"] == "cls" else float("nan")})
    return rows


# ------------------------------------------------------------------------------------------------ bootstrap
def wauroc(y: np.ndarray, s: np.ndarray, w: np.ndarray) -> np.ndarray:
    """AUROC for every row of the case weights w (resamples x cases); ties count one half. NaN where a resample has no
    positive or no negative case."""
    order = np.argsort(s, kind="mergesort")
    s, y, w = s[order], y[order], w[:, order]
    starts = np.r_[0, np.flatnonzero(np.diff(s) != 0) + 1]
    wp = np.add.reduceat(w * (y == 1), starts, axis=1)
    wn = np.add.reduceat(w * (y == 0), starts, axis=1)
    below = np.cumsum(wn, axis=1) - wn
    num = (wp * (below + 0.5 * wn)).sum(1)
    den = wp.sum(1) * wn.sum(1)
    return np.where(den > 0, num / np.maximum(den, 1), np.nan)


def pair_statistics(labels: pd.DataFrame, runs: list[dict], n_boot: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Dataset means and differences of every backbone-dataset pair with 95% percentile-bootstrap intervals. The held-out
    cases of a dataset are resampled with replacement, with the same resampled cases for every label, model and backbone;
    the labels are not resampled. A model enters only when it has a held-out value for every label of the dataset."""
    d = labels[(labels.seed == 42) & labels["mode"].isin(MODES)]
    val: dict = defaultdict(dict)   # (task, backbone, dataset, label) -> (method, mode) -> held-out value
    for r in d.itertuples():
        val[(r.task, r.backbone, r.dataset, r.label)][(r.method, r.mode)] = r.heldout
    arr: dict = defaultdict(dict)   # the same keys -> held-out per-case arrays
    for run in runs:
        if run["seed"] == 42 and run["mode"] in MODES:
            for label, splits in run["data"].items():
                key = (run["task"], run["backbone"], run["dataset"], label)
                if "test" in splits and (run["method"], run["mode"]) in val.get(key, {}):
                    arr[key][(run["method"], run["mode"])] = splits["test"]
    universe, weights, cases = {}, {}, {}
    for task, dataset in sorted({(t, c) for (t, _, c, _) in arr}):
        ids = sorted({i for (t, _, c, _), models in arr.items() if (t, c) == (task, dataset) for a in models.values() for i in a[0]})
        universe[(task, dataset)] = {i: k for k, i in enumerate(ids)}
        rng = np.random.default_rng([SEED, zlib.crc32(f"{task}/{dataset}".encode())])
        n = cases[(task, dataset)] = len(ids)
        w = np.zeros((n_boot, n), dtype=np.float32)   # how often each case is drawn in each resample
        draw = rng.integers(0, n, (n_boot, n))
        for b in range(n_boot):
            w[b] = np.bincount(draw[b], minlength=n)
        weights[(task, dataset)] = w

    means, diffs = [], []
    for task, backbone, dataset in sorted({k[:3] for k in val}):
        labs = sorted(lab for (t, b, c, lab) in val if (t, b, c) == (task, backbone, dataset))
        uni, w = universe[(task, dataset)], weights[(task, dataset)]
        P, B = {}, {}   # (method, mode) -> label values, label resamples (labels x resamples)
        for model in itertools.product(PAIR_METHODS[task], MODES):
            if not all(model in arr[(task, backbone, dataset, lab)] for lab in labs):
                continue
            pv, bv = [], []
            for lab in labs:
                a = arr[(task, backbone, dataset, lab)][model]
                wl = w[:, np.array([uni[i] for i in a[0]])]
                if task == "cls":
                    y, s = a[1].astype(int), a[2]
                    pv.append(float(wauroc(y, s, np.ones((1, len(y)), dtype=np.float32))[0]))
                    bv.append(wauroc(y, s, wl))
                else:
                    dice, ok = a[1], a[2]
                    pv.append(float(dice[ok].mean()))
                    den = wl @ ok.astype(np.float32)
                    bv.append(np.where(den > 0, (wl @ np.where(ok, dice, 0.0).astype(np.float32)) / np.maximum(den, 1), np.nan))
                assert abs(pv[-1] - val[(task, backbone, dataset, lab)][model]) < 1e-6, (task, backbone, dataset, lab, model)
            P[model], B[model] = np.array(pv), np.vstack(bv)

        def estimate(terms):   # [((method, mode), weight)] -> value of the dataset mean, lower and upper bound
            v = sum(wt * P[k].mean() for k, wt in terms)
            with np.errstate(all="ignore"):   # a classification resample of a label without both classes is left out of the mean
                b = sum(wt * np.nanmean(B[k], axis=0) for k, wt in terms)
            lo, hi = np.nanpercentile(b, [2.5, 97.5])
            return dict(value=float(v), lo=float(lo), hi=float(hi), n_labels=len(labs))

        base = dict(task=task, backbone=backbone, dataset=dataset)
        for method, mode in P:
            means.append({**base, "method": method, "mode": mode, **estimate([((method, mode), 1.0)])})
        head = HEAD[task]
        compare = [("Q1", f"{m} - lin", (m, "joint"), ("lin", "joint")) for m in LINEAR[task]]
        compare += [("Q2", f"{head} - lin", (head, "joint"), ("lin", "joint")), ("Q2", "lora - lora_lin", ("lora", "joint"), ("lora_lin", "joint"))]
        compare += [("Q3", f"joint - pertask, {m}", (m, "joint"), (m, "pertask")) for m in (head, "lora")]
        for question, name, a, b in compare:
            if a in P and b in P:
                diffs.append({**base, "question": question, "comparison": name, **estimate([(a, 1.0), (b, -1.0)])})
    return pd.DataFrame(means), pd.DataFrame(diffs), cases


# ------------------------------------------------------------------------------------------------ tables
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, required=True, help="root of the run folders")
    ap.add_argument("--out", type=Path, required=True, help="folder for the output files")
    ap.add_argument("--resamples", type=int, default=N_BOOT, help="bootstrap resamples (the paper uses 4000)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--check-selection", action="store_true",
                    help="recompute the selection metric of every kept validation and write the first iteration with the best value to runs.csv")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def say(text: str = "") -> None:
        lines.append(text)
        print(text, flush=True)

    def show(title: str, table) -> None:
        say(f"\n{title}\n" + ("(no runs)" if table.empty else table.to_string(float_format=lambda v: f'{v:.3f}', na_rep='-')))

    def save(table: pd.DataFrame, name: str) -> None:
        table.to_csv(args.out / name, index=False)

    def order(table: pd.DataFrame, by: list[str]) -> pd.DataFrame:   # rows in the order of the paper
        rank = {"task": ["cls", "seg"], "backbone": BACKBONES, "dataset": [c for s in LABELS.values() for c in s]}
        return table.sort_values(by, key=lambda col: col.map(lambda v: rank[col.name].index(v)) if col.name in rank else col, kind="stable")

    # ---- runs and their labels
    found = find_runs(args.runs)
    if not found:
        raise SystemExit(f"no run folder of the paper under {args.runs}")
    jobs = [(r, args.check_selection) for r in found]
    with Pool(args.workers) as pool:
        runs = pool.map(read_run, jobs, chunksize=4) if args.workers > 1 else [read_run(j) for j in jobs]
    table = pd.DataFrame([{k: v for k, v in r.items() if k not in ("data", "names")} for r in runs])
    table["path"] = [str(Path(p).relative_to(args.runs)) for p in table.path]
    save(table, "runs.csv")
    runs = [r for r in runs if not r["note"]]
    labels = pd.DataFrame([row for r in runs for row in label_rows(r)])
    save(labels, "run_labels.csv")
    say(f"run folders: {len(table)} found, {len(runs)} used ({(table.note != '').sum()} left out, see the column note of runs.csv)")
    say(table[table.note == ""].groupby(["task", "mode", "seed"]).size().rename("runs").to_string())
    if args.check_selection:
        same = table.first_best_iteration == table.selected_iteration
        say(f"selected iteration = first iteration with the best recomputed selection value: {int(same.sum())} of {int(table.first_best_iteration.notna().sum())} runs")

    # ---- dataset means of every model with all labels of its dataset
    n_expected = labels.groupby(["task", "dataset"]).label.nunique()
    g = labels.groupby(KEYS + ["mode", "method", "seed"]).agg(value=("heldout", "mean"), selection=("selection", "mean"), n_labels=("label", "nunique")).reset_index()
    means = order(g[[n == n_expected[(t, c)] for t, c, n in zip(g.task, g.dataset, g.n_labels)]], KEYS)
    save(means, "dataset_means.csv")
    main42 = means[(means.seed == 42) & (means["mode"] == "joint")]

    # ---- pairs: dataset means and differences with intervals (Tabs. 1-3, 6, 11; Figs. 4, 5, 7)
    pm, pd_, cases = pair_statistics(labels, runs, args.resamples)
    pm, pd_ = order(pm, KEYS), order(pd_, ["question", "task", "backbone", "dataset"])
    save(pm, "pair_means.csv")
    save(pd_, "pair_diffs.csv")
    say("\nheld-out cases resampled per dataset: " + ", ".join(f"{c} {n}" for (_, c), n in cases.items()))

    def part(name: str, run) -> None:   # a table whose runs are missing is skipped, so a subset of the runs can be analyzed
        try:
            run()
        except (KeyError, ValueError, AttributeError, IndexError) as err:
            say(f"\n{name}: skipped, the runs of this table are not all there ({type(err).__name__}: {err})")

    def questions() -> None:
        wide = pm.pivot_table(index=KEYS, columns=["mode", "method"], values="value", sort=False)
        for task in LABELS:
            if task not in wide.index.get_level_values("task"):
                continue
            w, h = wide.xs(task, level="task"), HEAD[task]
            show(f"Q1, linear head held fixed, all-label models ({task})", w["joint"].reindex(columns=["lin"] + LINEAR[task]).dropna(how="all"))
            show(f"Q2, linear versus expressive head on the frozen encoder and with LoRA, all-label models ({task})", w["joint"].reindex(columns=["lin", h, "lora_lin", "lora"]).dropna(how="all"))
            show(f"Q3, per-label versus all-label models ({task})", w.reindex(columns=[(mo, m) for m in ("lora", h) for mo in MODES]).dropna(how="all"))
            show(f"Expressive head, all-label models ({task})", w["joint"].reindex(columns=[h] + ADAPTED[task]).dropna(how="all"))
        count = pd_.groupby(["question", "task", "comparison"], sort=False).value.agg(pairs="size", higher=lambda v: int((v > 0).sum()), lower=lambda v: int((v < 0).sum()))
        show("Differences per backbone-dataset pair (pair_diffs.csv): pairs, and pairs with a higher or lower first model", count)
    part('questions', questions)

    # ---- per label: per-label and all-label model of the expressive head and of LoRA (Figs. 8, 9)
    def label_modes() -> None:
        d = labels[(labels.seed == 42) & labels["mode"].isin(MODES) & np.array([m in (HEAD[t], "lora") for t, m in zip(labels.task, labels.method)])]
        lm = d.pivot_table(index=KEYS + ["label", "method"], columns="mode", values="heldout", sort=False).reindex(columns=list(MODES)).reset_index()
        lm["diff"] = lm.joint - lm.pertask
        save(order(lm, KEYS), "label_modes.csv")
    part('label_modes', label_modes)

    # ---- training budget in segmentation (Tab. 12)
    def budget() -> None:
        b = means[(means.task == "seg") & means.dataset.isin(LONG) & (means.seed == 42) & means.method.isin([HEAD["seg"], "lora", "fullft"])]
        show("Training budget in segmentation: per-structure models at 1600 and 8000 steps, all-label model at 24 000 steps",
             b.pivot_table(index=["backbone", "dataset"], columns=["method", "mode"], values="value", sort=False)
              .reindex(columns=[(m, mo) for m in (HEAD["seg"], "lora", "fullft") for mo in ("pertask_cm", "pertask", "joint")]))
    part('budget', budget)

    # ---- seed repeats of the all-label models (Tabs. 8, 9)
    def seeds() -> None:
        s = means[(means["mode"] == "joint") & np.array([m in SEEDED[t] for t, m in zip(means.task, means.method)])]
        seeds = s.pivot_table(index=KEYS + ["method"], columns="seed", values="value", sort=False)
        seeds.columns = [f"seed{c}" for c in seeds.columns]
        seeds = seeds.assign(n_seeds=seeds.notna().sum(axis=1), mean=seeds.mean(axis=1), sd=seeds.std(axis=1)).reset_index()
        save(seeds, "seeds.csv")
        rep = seeds[seeds.n_seeds > 1]
        for task in LABELS:
            r = rep[rep.task == task]
            if r.empty:
                continue
            show(f"Seed repeats ({task}): mean and standard deviation over seeds",
                 r.pivot_table(index=["backbone", "dataset"], columns="method", values=["mean", "sd"], sort=False).swaplevel(axis=1).reindex(columns=[(m, c) for m in SEEDED[task] for c in ("mean", "sd")]))
            say("median standard deviation over seeds: " + ", ".join(f"{m} {r[r.method == m].sd.median():.3f}" for m in SEEDED[task]))
            base = "lin" if task == "cls" else HEAD[task]
            x = s[s.task == task].pivot_table(index=["backbone", "dataset", "seed"], columns="method", values="value")
            x = (x.lora - x[base]).dropna()
            say(f"lora ahead of {base} in {int((x > 0).sum())} of {len(x)} dataset-seed pairs")
    part('seeds', seeds)

    # ---- alternative settings of full fine-tuning (Tab. 7)
    def fullft_settings() -> None:
        cols = ["lin", "lora", "fullft"] + FULLFT_SETTINGS
        f = main42[(main42.task == "cls") & main42.method.isin(cols)].pivot_table(index=["backbone", "dataset"], columns="method", values="value", sort=False)
        f = f.reindex(columns=cols).dropna(subset=FULLFT_SETTINGS, how="all")
        sel = labels[(labels.task == "cls") & (labels.seed == 42) & (labels["mode"] == "joint") & labels.method.isin(FULLFT_SETTINGS)]
        best = sel.groupby(["backbone", "method"]).selection.mean().groupby("backbone").idxmax().map(lambda k: k[1])
        f["best_selection"] = f.index.get_level_values("backbone").map(best)
        save(f.reset_index(), "fullft_settings.csv")
        show("Alternative settings of full fine-tuning (cls, all-label models); best_selection: setting with the best selection AUROC of the backbone", f)
        sd = labels[(labels.task == "cls") & (labels.seed == 42) & (labels["mode"] == "joint") & (labels.method == "fullft")]
        say("median over labels of the standard deviation of the held-out probabilities, full fine-tuning with default settings: "
            + ", ".join(f"{bb} {v:.3f}" for bb, v in sd.groupby("backbone", sort=False).heldout_probability_sd.median().items()))
    part('fullft_settings', fullft_settings)

    # ---- learning rate of the attentive probe (Tab. 10)
    def attn_lr() -> None:
        a = main42[(main42.task == "cls") & main42.method.isin(["lin", *ATTN_RATES])].copy()
        a = a[a.groupby(["backbone", "dataset"]).method.transform("nunique") == 1 + len(ATTN_RATES)]
        a["learning_rate"] = a.method.map(ATTN_RATES)
        rates = a[a.method != "lin"].sort_values("method", key=lambda m: m.map(list(ATTN_RATES).index), kind="stable")
        rates = rates.sort_values("method", key=lambda m: m != "attn", kind="stable")   # the default rate first: it is kept on a tie
        chosen = rates.loc[rates.groupby(["backbone", "dataset"], sort=False).selection.idxmax()]
        a["chosen"] = a.index.isin(chosen.index)
        a = a.rename(columns={"value": "heldout"})[["backbone", "dataset", "method", "learning_rate", "selection", "heldout", "chosen"]]
        save(a, "attn_lr.csv")
        t = a.pivot_table(index=["backbone", "dataset"], columns="method", values="heldout", sort=False).reindex(columns=["lin", *ATTN_RATES])
        t["chosen"] = chosen.set_index(["backbone", "dataset"]).method.reindex(t.index)
        show("Learning rate of the attentive probe (cls, all-label models); chosen: rate with the best selection AUROC", t)
    part('attn_lr', attn_lr)

    (args.out / "summary.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
