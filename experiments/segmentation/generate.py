#!/usr/bin/env python3
"""Write the YAML configs of the segmentation experiments, one per run.

    python generate.py                               # every segmentation run of the paper
    python generate.py --only '^amos22/tapct/'       # a subset (regex on the run name)
    python generate.py --list                        # print the run names, write nothing

A run is named ``<dataset>/<backbone>/<mode>/<method>/<structure|config>`` and its config is written to
``<out-root>/<that name>.yaml``. Data roots come from ``../paths.env`` (template: ``../paths.env.example``); a dataset
whose ``FM_DATA_*`` key is unset is skipped.

Training set-up (identical for every backbone, method and mode)
* AdamW, 2 crops per iteration and 2 iterations per optimizer step, linear warmup over the first 10% of the steps,
  cosine decay to 1e-6, bf16 mixed precision, no gradient clipping.
* Loss: Dice + binary cross-entropy on one sigmoid channel per structure.
* Crops are centered on foreground with probability 0.67; left-right flip and random zoom (0.85 to 1.15), each with
  probability 0.5.
* Validation on whole volumes (sliding window) every 1000 optimizer steps (every 200 in ``pertask_cm``); the checkpoint with the highest selection Dice
  is kept in ``checkpoints/best``. TotalSegmentator runs validate on the selection split only and are evaluated on the
  held-out split once, at that checkpoint (``evaluate_checkpoint.py`` with the config in ``eval/``).

Modes
* ``joint``: one model for all structures of the dataset, 8000 optimizer steps (KiTS23, LiTS, MSD Pancreas).
* ``joint_lm``: the same with 24 000 steps, used for the two datasets with 15 structures (AMOS22, TotalSegmentator).
* ``pertask``: one model per structure, 8000 steps.
* ``pertask_cm``: one model per structure, 1600 steps, so that the 15 models of a dataset together train as many steps
  as its all-structure model.
* ``joint_s43``, ``joint_s44``: the all-structure config trained with seed 43 or 44 (all other runs use seed 42). The
  seed is written in a ``# seed: N`` line at the top of the config and is passed to the trainer with ``--seed N``.

Methods (``METHODS`` below gives the learning rates and weight decays)
* ``lin``, ``dec``: frozen encoder with the linear head (a 1 x 1 x 1 convolution on the last feature map) or the
  multi-depth decoder.
* ``lora``, ``fullft``: LoRA or full fine-tuning beneath the decoder.
* ``lora_lin``, ``fullft_lin``: the same two beneath the linear head.

Backbone inputs
* TAP-CT: LPS orientation, in-plane resize to 224, native slice spacing; windows of 12 x 224 x 224.
* SPECTRE: RAS orientation, 1.0 mm isotropic, intensities from [-1000, 1000] HU to [0, 1]; windows of 64 x 128 x 128.
* Jolia: RAI orientation, 1.5 mm isotropic; windows of 192^3; the model clamps HU at -1024 and expands the scan into
  its CT windows.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_ENV = HERE.parent / "paths.env"
sys.path.insert(0, str(HERE))
from totalseg_classes import MERGE_15, VALUE_15  # noqa: E402

SITE: dict[str, str] = {}
SAVE_ROOT = ""  # <FM_SAVE_ROOT>/seg, set by configure()


def load_site_env(path: Path) -> dict[str, str]:
    """Parse ``KEY=value`` lines (blank lines, ``#`` comments and quotes allowed)."""
    out: dict[str, str] = {}
    for raw in Path(path).read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        line = line.split(" #", 1)[0].strip()
        if "=" not in line:
            raise ValueError(f"{path}: expected KEY=value, got {raw!r}")
        key, value = line.split("=", 1)
        if value.strip().strip("'\""):
            out[key.strip()] = value.strip().strip("'\"")
    return out


def configure(env: dict[str, str]) -> None:
    global SAVE_ROOT
    if not env.get("FM_SAVE_ROOT"):
        raise KeyError("paths.env is missing FM_SAVE_ROOT")
    SITE.clear()
    SITE.update(env)
    SAVE_ROOT = f"{SITE['FM_SAVE_ROOT'].rstrip('/')}/seg"
    label_map = Path(SITE.get("FM_DATA_TOTALSEG", "")) / "label_map_15.json"
    if "FM_DATA_TOTALSEG" in SITE and label_map.is_file():
        if json.loads(label_map.read_text()) != {"background": 0, **VALUE_15}:
            raise ValueError(f"{label_map} disagrees with totalseg_classes.VALUE_15")


def _site(key: str) -> str:
    try:
        return SITE[key]
    except KeyError as e:
        raise KeyError(f"{key} is not set in paths.env but this config needs it") from e


# ----------------------------------------------------------------------------- datasets
AMOS_ORGANS = [
    "spleen",
    "right_kidney",
    "left_kidney",
    "gallbladder",
    "esophagus",
    "liver",
    "stomach",
    "aorta",
    "postcava",
    "pancreas",
    "right_adrenal",
    "left_adrenal",
    "duodenum",
    "bladder",
    "prostate_uterus",
]  # AMOS22 label values 1..15 in this order

# class_values: the label-map values that make up each structure (a structure may contain others).
DATASETS: dict[str, dict] = {
    "amos22": {
        "root_key": "FM_DATA_AMOS22",
        "manifest": "amos22.csv",
        "channels": AMOS_ORGANS,
        "class_values": {name: [i + 1] for i, name in enumerate(AMOS_ORGANS)},
    },
    "kits23": {
        "root_key": "FM_DATA_KITS23",
        "manifest": "kits23.csv",
        "channels": ["kidney", "tumor", "cyst"],
        "class_values": {"kidney": [1, 2, 3], "tumor": [2], "cyst": [3]},
    },
    "lits": {
        "root_key": "FM_DATA_MSD",
        "manifest": "lits.csv",
        "channels": ["liver", "tumor"],
        "class_values": {"liver": [1, 2], "tumor": [2]},
    },
    "msd_pancreas": {
        "root_key": "FM_DATA_MSD",
        "manifest": "msd_pancreas.csv",
        "channels": ["pancreas", "tumor"],
        "class_values": {"pancreas": [1, 2], "tumor": [2]},
    },
    # TotalSegmentator with the 15 merged structures of totalseg_classes.py (labels_15.nii.gz, totalseg_labelmaps.py)
    "totalseg": {
        "root_key": "FM_DATA_TOTALSEG",
        "manifest": "totalseg.csv",
        "channels": list(MERGE_15),
        "class_values": {k: [VALUE_15[k]] for k in MERGE_15},
        "test_at_end": True,
    },
}
MANY_STRUCTURES = ("amos22", "totalseg")  # the two datasets with 15 structures

# ----------------------------------------------------------------------------- methods
# lr / wd: the optimizer's values. Methods with backbone_lr train the encoder and the head with separate learning rates.
METHODS: dict[str, dict] = {
    "lin": {"mode": "frozen_backbone", "head": "linear", "lora": False, "lr": 1e-2, "wd": 0.0},
    "dec": {"mode": "frozen_backbone", "head": "decoder", "lora": False, "lr": 1e-3, "wd": 1e-4},
    "lora": {"mode": "lora", "head": "decoder", "lora": True, "lr": 1e-4, "wd": 1e-4},
    "fullft": {"mode": "full_finetune", "head": "decoder", "lora": False, "lr": 1e-3, "wd": 1e-4, "backbone_lr": 2e-5, "head_lr": 1e-3},
}
METHODS["lora_lin"] = {**METHODS["lora"], "head": "linear", "backbone_lr": 1e-4, "head_lr": 1e-2, "head_wd": 0.0}
METHODS["fullft_lin"] = {**METHODS["fullft"], "head": "linear", "head_lr": 1e-2, "head_wd": 0.0}

# ----------------------------------------------------------------------------- runs of the paper
BACKBONE_DATASETS = {
    "tapct": ["amos22", "kits23", "lits", "msd_pancreas", "totalseg"],
    "spectre": ["amos22", "kits23", "lits", "msd_pancreas", "totalseg"],
    "jolia": ["amos22", "kits23", "lits", "msd_pancreas"],
}
ALL_STRUCTURE_METHODS = {
    "tapct": ["lin", "dec", "lora", "fullft", "lora_lin", "fullft_lin"],
    "spectre": ["lin", "dec", "lora", "fullft", "lora_lin", "fullft_lin"],
    "jolia": ["dec", "lora", "fullft"],
}
PER_STRUCTURE_METHODS = ["dec", "lora"]
SEED_MODES = {"joint_s43": 43, "joint_s44": 44}
SEED_METHODS = ["dec", "lora", "fullft"]
SEED_DATASETS = {**BACKBONE_DATASETS, "jolia": ["kits23", "lits", "msd_pancreas"]}
# Training budget on the 15-structure datasets: per-structure models with 8000 and with 1600 steps.
BUDGET_BACKBONES = ["tapct", "spectre"]
BUDGET_METHODS = ["dec", "lora", "fullft"]

Run = tuple[str, str, str, str, str | None]  # dataset, backbone, mode, method, structure (None for all structures)


def all_structure_mode(dataset: str) -> str:
    return "joint_lm" if dataset in MANY_STRUCTURES else "joint"


def paper_runs() -> list[Run]:
    runs: list[Run] = []
    for dataset, spec in DATASETS.items():
        for backbone, datasets in BACKBONE_DATASETS.items():
            if dataset not in datasets:
                continue
            runs += [(dataset, backbone, all_structure_mode(dataset), m, None) for m in ALL_STRUCTURE_METHODS[backbone]]
            per_structure = [("pertask", m) for m in PER_STRUCTURE_METHODS]
            if dataset in MANY_STRUCTURES and backbone in BUDGET_BACKBONES:
                per_structure.append(("pertask", "fullft"))
                per_structure += [("pertask_cm", m) for m in BUDGET_METHODS]
            runs += [(dataset, backbone, mode, m, c) for mode, m in per_structure for c in spec["channels"]]
            if dataset in SEED_DATASETS[backbone]:
                runs += [(dataset, backbone, mode, m, None) for mode in SEED_MODES for m in SEED_METHODS]
    return runs


def run_name(run: Run) -> str:
    dataset, backbone, mode, method, structure = run
    return f"{dataset}/{backbone}/{mode}/{method}/{structure or 'config'}"


# ----------------------------------------------------------------------------- schedule and geometry
STEPS = {"joint": 8000, "pertask": 8000, "joint_lm": 24000, "pertask_cm": 1600}  # optimizer steps
VAL_EVERY_STEPS = 1000
SAVE_EVERY_STEPS = 500  # steps between the checkpoints a stopped run resumes from
MICRO_BATCH = 2  # crops per iteration
ACCUM = 2  # iterations per optimizer step
LORA = {"r": 16, "alpha": 32.0, "dropout": 0.1}
ROI = {"tapct": (12, 224, 224), "spectre": (64, 128, 128), "jolia": (192, 192, 192)}
SW = {"tapct": {"overlap": 0.5, "batch": 4}, "spectre": {"overlap": 0.25, "batch": 8}, "jolia": {"overlap": 0.5, "batch": 2}}
GEOMETRY = {
    "tapct": ["        orientation: LPS", "        inplane_size: 224"],
    "spectre": ["        orientation: RAS", "        target_spacing: [1.0, 1.0, 1.0]"],
    "jolia": ["        orientation: RAI", "        target_spacing: [1.5, 1.5, 1.5]"],
}
FG_PROB = 0.67


# ----------------------------------------------------------------------------- yaml pieces
def _channels(dataset: str, structure: str | None) -> list[str]:
    spec = DATASETS[dataset]
    if structure is None:
        return list(spec["channels"])
    if structure not in spec["channels"]:
        raise ValueError(f"{dataset}: unknown structure {structure!r}")
    return [structure]


def _yaml_list(values: list) -> str:
    return "[" + ", ".join(str(v) for v in values) + "]"


def _transforms(backbone: str, train: bool) -> str:
    lines = []
    if backbone == "spectre":
        lines.append(
            "          - {name: ScaleIntensityRange, keys: data, a_min: -1000.0, a_max: 1000.0, "
            "b_min: 0.0, b_max: 1.0, clip: true}"
        )
    if train:
        # volumes are (z, y, x): axis 2 is left-right
        lines.append("          - {name: RandomFlip3D, keys: [data, seg_target], prob: 0.5, axis_prob: 1.0, axes: [2]}")
        lines.append(
            "          - {name: RandomZoom3D, keys: [data, seg_target], prob: 0.5, scale: [0.85, 1.15], "
            "mask_keys: [seg_target]}"
        )
    return "\n".join(lines) if lines else "          []"


def _dataset_entry(dataset: str, backbone: str, split: str, structure: str | None) -> str:
    spec = DATASETS[dataset]
    chans = _channels(dataset, structure)
    cv = ", ".join(f"{c}: {_yaml_list(spec['class_values'][c])}" for c in chans)
    train = split == "train"
    body = [
        "      - name: ct_segmentation",
        f"        data_root: {_site(spec['root_key'])}",
        f"        manifest: {HERE / 'manifests' / spec['manifest']}",
        f"        split: {split}",
        f"        dataset_name: {dataset}",
        f"        channels: {_yaml_list(chans)}",
        f"        class_values: {{{cv}}}",
        *GEOMETRY[backbone],
    ]
    if train:
        body += [f"        patch_size: {_yaml_list(list(ROI[backbone]))}", f"        fg_prob: {FG_PROB}"]
    else:
        # whole volumes: one uint8 label map instead of one channel per structure
        body.append("        target_format: labelmap")
    # resampled volumes are cached on disk; FM_SEG_CACHE moves the cache out of the run root
    cache = SITE.get("FM_SEG_CACHE", f"{SAVE_ROOT}/cache")
    body += [f"        cache_dir: {cache}", "        transform:", _transforms(backbone, train)]
    return "\n".join(body)


def _model(backbone: str, method: str, chans: list[str], dataset: str) -> str:
    spec = METHODS[method]
    values = ", ".join(_yaml_list(DATASETS[dataset]["class_values"][c]) for c in chans)
    lines = ["model:", "  name: seg_probe", f"  backbone: {backbone}"]
    if backbone == "jolia":
        lines.append(f"  pretrained_name: {SITE.get('FM_JOLIA_WEIGHTS', 'raidium/Jolia')}")
    lines += [
        f"  num_classes: {len(chans)}",
        f"  class_values: [{values}]",
        f"  head_type: {spec['head']}",
        f"  roi_size: {_yaml_list(list(ROI[backbone]))}",
        f"  sw_overlap: {SW[backbone]['overlap']}",
        f"  sw_batch_size: {SW[backbone]['batch']}",
        f"  training_mode: {spec['mode']}",
    ]
    if spec["lora"]:
        lines += [f"  lora_r: {LORA['r']}", f"  lora_alpha: {LORA['alpha']}", f"  lora_dropout: {LORA['dropout']}"]
    if spec.get("backbone_lr") is not None:
        lines += [
            f"  backbone_lr: {spec['backbone_lr']}",
            f"  head_lr: {spec['head_lr']}",
            f"  backbone_weight_decay: {spec['wd']}",
            f"  head_weight_decay: {spec.get('head_wd', spec['wd'])}",
        ]
    return "\n".join(lines)


def render_config(
    dataset: str, backbone: str, mode: str, method: str, structure: str | None, include_test: bool = True
) -> str:
    seed = SEED_MODES.get(mode)
    if seed is not None:  # a seed repeat is the all-structure config; only the run folder and the seed differ
        mode = all_structure_mode(dataset)
    if (mode in ("pertask", "pertask_cm")) != (structure is not None):
        raise ValueError("per-structure modes need a structure; all-structure modes take structure=None")
    method_spec = METHODS[method]
    steps = STEPS[mode]
    iterations = steps * ACCUM
    val_every = VAL_EVERY_STEPS * ACCUM
    save_every = SAVE_EVERY_STEPS * ACCUM
    if mode == "pertask_cm":  # eight validations, as in an 8000-step run
        val_every = save_every = steps // 8 * ACCUM
    warmup = max(1, int(round(0.1 * steps)))
    chans = _channels(dataset, structure)
    names = "\n".join(f"          - {c}" for c in chans)
    test_entry = "\n" + _dataset_entry(dataset, backbone, "test", structure) if include_test else ""
    header = (
        f"# segmentation {dataset} {backbone} {mode} {method}" + (f" {structure}" if structure else "")
        + f"\n# {steps} optimizer steps x {ACCUM} iterations = {iterations} iterations of {MICRO_BATCH} crops"
        + (f"\n# seed: {seed}" if seed is not None else "")
    )
    return f"""{header}
fabric:
  num_devices: 1
  num_nodes: 1
  precision: bf16-mixed
trainer:
  name: supervised
  batch_keys:
    input_kwargs: {{data: data, seg_target: seg_target, seg_mask: seg_mask}}
  optimizer:
    name: adamw
    learning_rate: {method_spec['lr']}
    weight_decay: {method_spec['wd']}
  lr_scheduler:
    name: warmup_cosine
    max_iterations: {steps}
    warmup_factor: 0.01
    warmup_iterations: {warmup}
    warmup_method: linear
    end_lr: 1.0e-6
  num_iterations: {iterations}
  gradient_clipping: 0.0
  gradient_accumulation_steps: {ACCUM}
  data:
    training_datasets:
{_dataset_entry(dataset, backbone, "train", structure)}
    validation_datasets:
{_dataset_entry(dataset, backbone, "val", structure)}{test_entry}
    training_dataloader: {{name: dataloader, batch_size: {MICRO_BATCH}, num_workers: 8, pin_memory: false}}
    validation_dataloaders:
      - {{name: dataloader, batch_size: 1, num_workers: 4, pin_memory: false}}
  validation_settings:
    validation_interval: {val_every}
    compute_losses: false
    metrics:
      - name: seg_dice
        display_name: val_dice
        class_names:
{names}
        arg_bindings: {{dice: dice, dice_valid: dice_valid}}
  losses:
    - name: dice_bce_seg
      multiplier: 1.0
      dice_weight: 1.0
      bce_weight: 1.0
      arg_bindings: {{seg_preds: seg_logits, seg_targets: seg_target, seg_mask: seg_mask}}
{_model(backbone, method, chans, dataset)}
hooks:
  validation_case_json:
    name: validation_case_json
    output_dir: val_case_metrics
    write_csv: true
    write_json: false
  logging:
    name: logging
    log_interval: {5 * ACCUM}
    log_metrics: true
  tb_logger:
    name: tensorboard_logging
    log_interval: {20 * ACCUM}
    log_metrics: true
  checkpoint_hook:
    name: checkpoint
    save_interval: {save_every}
    save_best: true
    monitor_metric: val/metric/val_dice
    mode: max
    trainable_only: true
    max_checkpoints: 2
    best_metrics:
      - val/metric/val_dice
"""


def main() -> None:
    ap = argparse.ArgumentParser(description="Write the YAML configs of the segmentation experiments.")
    ap.add_argument("--env", type=Path, default=DEFAULT_ENV, help="site paths file (default: ../paths.env)")
    ap.add_argument("--out-root", type=Path, default=HERE, help="where the config tree is written")
    ap.add_argument("--only", default=None, help="regex on 'dataset/backbone/mode/method/<structure|config>'")
    ap.add_argument("--list", action="store_true", help="print the run names and write nothing")
    args = ap.parse_args()
    only = re.compile(args.only) if args.only else None
    runs = [r for r in paper_runs() if only is None or only.search(run_name(r))]
    if args.list:
        print("\n".join(run_name(r) for r in runs))
        return
    configure(load_site_env(args.env))
    skipped: list[str] = []
    n = 0
    for run in runs:
        dataset = run[0]
        key = DATASETS[dataset]["root_key"]
        if key not in SITE:
            if f"{dataset}: {key} unset" not in skipped:
                skipped.append(f"{dataset}: {key} unset")
            continue
        path = args.out_root / f"{run_name(run)}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        test_at_end = DATASETS[dataset].get("test_at_end", False)
        path.write_text(render_config(*run, include_test=not test_at_end))
        if test_at_end:
            # training validates on the selection split only; evaluate_checkpoint.py evaluates the selected checkpoint
            # on both splits afterwards with this config
            (path.parent / "eval").mkdir(exist_ok=True)
            (path.parent / "eval" / path.name).write_text(render_config(*run))
        n += 1
    print(f"wrote {n} configs under {args.out_root} (runs under {SAVE_ROOT})")
    for item in skipped:
        print(f"skipped {item}")


if __name__ == "__main__":
    main()
