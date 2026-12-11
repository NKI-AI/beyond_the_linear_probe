#!/usr/bin/env python3
"""Write the YAML configs of the classification experiments, one per run.

    python generate.py                                  # every classification run of the paper
    python generate.py --only '^fdg/tapct/joint/'       # a subset (regex on the run name)
    python generate.py --list                           # print the run names, write nothing

A run is named ``<dataset>/<backbone>/<mode>/<method>/<label|config>`` and its config is written to
``<out-root>/<that name>.yaml``. Data roots come from ``../paths.env`` (template: ``../paths.env.example``); a dataset
whose ``FM_DATA_*`` key is unset is skipped.

Training set-up (identical for every backbone, method and mode)
* 8000 training cases at batch size 1, AdamW, linear warmup over the first 10% of the optimizer steps, cosine decay to
  1e-6, bf16 mixed precision, no gradient clipping.
* Loss: binary cross-entropy summed over the labels a case has, with one positive weight per label
  (negatives / positives of the training split, clamped to [0.05, 20]).
* Augmentation: left-right flip and random zoom (0.85 to 1.15), each with probability 0.5.
* Validation on the selection and held-out splits every 1000 cases; the checkpoint with the highest selection AUROC is
  kept in ``checkpoints/best``.

Modes
* ``joint``: one model for all labels of the dataset.
* ``pertask``: one model per label.
* ``joint_s43``, ``joint_s44``: the ``joint`` config trained with seed 43 or 44 (all other runs use seed 42). The seed is
  written in a ``# seed: N`` line at the top of the config and is passed to the trainer with ``--seed N``.

Methods (``METHODS`` below gives the learning rates and weight decays)
* ``lin``, ``attn``: frozen encoder with the linear head or the attentive probe.
* ``lora``, ``attnft``, ``fullft``: LoRA, attention-only fine-tuning or full fine-tuning beneath the attentive probe.
* ``lora_lin``, ``attnft_lin``, ``fullft_lin``: the same three beneath the linear head.
* ``fullft_lowlr``, ``fullft_llrd``, ``fullft_accum``: full fine-tuning with a four times lower encoder learning rate,
  with layer-wise learning-rate decay 0.75, or with 8 cases per optimizer step and gradient clipping at 1.0.
* ``attn_lr3e5``, ``attn_lr3e4``, ``attn_lr1e3``: the attentive probe at other learning rates.

Backbone inputs
* TAP-CT (``fomofo/tap-ct-b-3d``): LPS orientation, in-plane resize to 224 x 224, native slice spacing; windows of
  12 slices with overlap 0.75 cover the whole scan and their CLS tokens form the input of the head. Training uses at
  most 32 random windows per scan, evaluation uses all of them.
* SPECTRE (``cclaess/SPECTRE-Large``): RAS orientation, 0.5 x 0.5 x 1.0 mm, center crop or pad to 512 x 512 x 256,
  intensities from [-1000, 1000] HU to [0, 1]; the scan is cut into 4 x 4 x 4 crops of 128 x 128 x 64 and the
  pretrained feature combiner joins the crop features. Training uses a random block of 2 x 2 x 2 crops, evaluation
  uses all 64.
* Jolia (``raidium/Jolia``): RAI orientation, 1.5 mm isotropic, center crop or pad to 192^3; the model clamps HU at
  -1024 and expands the scan into its CT windows.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_ENV = HERE.parent / "paths.env"
SITE: dict[str, str] = {}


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


def _site(key: str) -> str:
    try:
        return SITE[key]
    except KeyError as e:
        raise KeyError(f"{key} is not set in paths.env but this config needs it") from e


# ----------------------------------------------------------------------------- datasets
# The 17 labels of CVPR26, in the order of the model's outputs: 15 AMOS findings, COVID-19 and LUNA25 malignancy.
CVPR26_LABELS = [
    "amos:adrenal_hyperplasia",
    "amos:ascites",
    "amos:atherosclerosis",
    "amos:cholecystitis",
    "amos:colorectal_cancer",
    "amos:fatty_liver",
    "amos:gallstone",
    "amos:hydronephrosis",
    "amos:kidney_stone",
    "amos:liver_calcifications",
    "amos:liver_cyst",
    "amos:liver_lesion",
    "amos:lymphadenopathy",
    "amos:renal_cyst",
    "amos:splenomegaly",
    "covid_ct:covid",
    "luna25:lung_nodule_malignancy",
]
AMOS_FINDINGS = [t.split(":", 1)[1] for t in CVPR26_LABELS if t.startswith("amos:")]
# An all-label CVPR26 model draws each training case from AMOS, COVID-CTset or LUNA25 with these probabilities.
CVPR26_SAMPLING = {"amos": 10.0 / 26.0, "covid_ct": 8.0 / 26.0, "luna25": 8.0 / 26.0}

DATASETS: dict[str, dict] = {
    "amos_covid_luna": {  # CVPR26
        "keys": ("FM_DATA_AMOS", "FM_DATA_COVID", "FM_DATA_LUNA"),
        "labels": [t.split(":", 1)[1] for t in CVPR26_LABELS],
    },
    "fdg": {
        "keys": ("FM_DATA_FDG",),
        "labels": ["NEGATIVE", "MELANOMA", "LUNG_CANCER", "LYMPHOMA"],
        "name": "fdg_autopet_cls",
        "labels_csv": "cls_labels.csv",
    },
    "rsna2022": {
        "keys": ("FM_DATA_RSNA2022",),
        "labels": ["patient_overall", "C1", "C2", "C3", "C4", "C5", "C6", "C7"],
        "name": "rsna2022_multilabel",
        "labels_csv": "labels.csv",
    },
    "rsna2023": {
        "keys": ("FM_DATA_RSNA2023",),
        "labels": ["any_injury", "kidney_injury", "liver_injury", "spleen_injury"],
        "name": "rsna2023_multilabel",
        "labels_csv": "labels.csv",
    },
    "rsna2019_ich": {
        "keys": ("FM_DATA_RSNA2019_ICH",),
        "labels": ["any", "epidural", "intraparenchymal", "intraventricular", "subarachnoid", "subdural"],
        "name": "rsna2019_ich",
        "labels_csv": "patient_table_stratified_5k.csv",
    },
}
BACKBONES = ["tapct", "spectre", "jolia"]

# ----------------------------------------------------------------------------- methods
# lr / wd: the optimizer's values. Methods with backbone_lr train the encoder and the head with separate values.
_FROZEN = {"backbone_lr": None, "head_lr": None, "backbone_wd": None, "head_wd": None}
_FINETUNE = {"backbone_lr": 2.0e-5, "head_lr": 1.0e-4, "backbone_wd": 0.05, "head_wd": 0.01}
_LINEAR_HEAD = {"head": "linear", "head_lr": 1.0e-3, "head_wd": 0.0}
METHODS: dict[str, dict] = {
    "lin": {"lr": 1.0e-3, "wd": 0.0, "mode": "frozen_backbone", "head": "linear", "adapt_attention": False, **_FROZEN},
    "attn": {"lr": 1.0e-4, "wd": 0.01, "mode": "frozen_backbone", "head": "attention", "adapt_attention": False, **_FROZEN},
    "lora": {"lr": 1.0e-4, "wd": 0.01, "mode": "lora", "head": "attention", "adapt_attention": True, **_FROZEN},
    # attention-only fine-tuning trains the attention projections that LoRA adapts, in full
    "attnft": {"lr": 2.0e-5, "wd": 0.05, "mode": "attention_finetune", "head": "attention", "adapt_attention": True, **_FINETUNE},
    "fullft": {"lr": 2.0e-5, "wd": 0.05, "mode": "full_finetune", "head": "attention", "adapt_attention": False, **_FINETUNE},
}
METHODS |= {
    "lora_lin": {**METHODS["lora"], "backbone_lr": 1.0e-4, "backbone_wd": 0.01, **_LINEAR_HEAD},
    "attnft_lin": {**METHODS["attnft"], **_LINEAR_HEAD},
    "fullft_lin": {**METHODS["fullft"], **_LINEAR_HEAD},
    "fullft_lowlr": {**METHODS["fullft"], "backbone_lr": 5.0e-6, "lr": 5.0e-6},
    "fullft_llrd": {**METHODS["fullft"], "layer_decay": 0.75},
    "fullft_accum": {**METHODS["fullft"], "accum": 8, "clip": 1.0},
    "attn_lr3e5": {**METHODS["attn"], "lr": 3.0e-5},
    "attn_lr3e4": {**METHODS["attn"], "lr": 3.0e-4},
    "attn_lr1e3": {**METHODS["attn"], "lr": 1.0e-3},
}

# ----------------------------------------------------------------------------- runs of the paper
ALL_LABEL_METHODS = ["lin", "attn", "lora", "attnft", "fullft", "lora_lin", "attnft_lin", "fullft_lin"]
PER_LABEL_METHODS = ["attn", "lora"]
SEED_MODES = {"joint_s43": 43, "joint_s44": 44}
SEED_METHODS = ["lin", "lora", "attnft", "fullft"]
ATTN_LR_METHODS = ["attn_lr3e5", "attn_lr3e4", "attn_lr1e3"]
FULLFT_METHODS = ["fullft_lowlr", "fullft_llrd", "fullft_accum"]
# Datasets on which the seed repeats and the learning-rate runs of the attentive probe were trained.
APPENDIX_DATASETS = {
    "tapct": ["amos_covid_luna", "fdg", "rsna2022", "rsna2023", "rsna2019_ich"],
    "spectre": ["amos_covid_luna", "fdg", "rsna2022", "rsna2023"],
    "jolia": ["amos_covid_luna", "fdg", "rsna2023"],
}

Run = tuple[str, str, str, str, str | None]  # dataset, backbone, mode, method, label (None for an all-label model)


def paper_runs() -> list[Run]:
    runs: list[Run] = []
    for dataset, spec in DATASETS.items():
        for backbone in BACKBONES:
            runs += [(dataset, backbone, "joint", m, None) for m in ALL_LABEL_METHODS]
            for method in PER_LABEL_METHODS:
                if (dataset, backbone, method) == ("rsna2019_ich", "spectre", "attn"):
                    continue
                runs += [(dataset, backbone, "pertask", method, label) for label in spec["labels"]]
            if dataset not in APPENDIX_DATASETS[backbone]:
                continue
            for mode in SEED_MODES:
                runs += [(dataset, backbone, mode, m, None) for m in SEED_METHODS if (backbone, m) != ("spectre", "fullft")]
            runs += [(dataset, backbone, "joint", m, None) for m in ATTN_LR_METHODS]
            if backbone in ("tapct", "spectre"):
                runs += [(dataset, backbone, "joint", m, None) for m in FULLFT_METHODS]
    return runs


def run_name(run: Run) -> str:
    dataset, backbone, mode, method, label = run
    return f"{dataset}/{backbone}/{mode}/{method}/{label or 'config'}"


# ----------------------------------------------------------------------------- schedule
NUM_CASES = 8000  # training cases per run (batch size 1); the trainer counts them as iterations
VAL_EVERY = 1000  # cases between validations
# SPECTRE takes about 90 minutes to evaluate the two RSNA19 ICH splits, so these runs validate four times instead of eight.
VAL_EVERY_PAIR = {("rsna2019_ich", "spectre"): 2000}
SAVE_EVERY = 500  # cases between the checkpoints a stopped run resumes from
POS_WEIGHT_MIN, POS_WEIGHT_MAX = 0.05, 20.0


# ----------------------------------------------------------------------------- yaml pieces
# Every scan is reoriented to the frame the backbone was pretrained in before it becomes a (Z, Y, X) array.
ORIENTATION = {"tapct": "LPS", "spectre": "RAS", "jolia": "RAI"}


def _size(backbone: str) -> list[int]:
    """Loader output (D, H, W) = (Z, Y, X)."""
    if backbone == "spectre":
        return [256, 512, 512]
    if backbone == "jolia":
        return [192, 192, 192]
    return [12, 224, 224]  # TAP-CT: the depth is ignored (keep_native_depth)


def _transforms(backbone: str, train: bool) -> str:
    lines = []
    if backbone == "spectre":
        lines.append(
            "          - {name: ScaleIntensityRange, keys: data, a_min: -1000.0, a_max: 1000.0, "
            "b_min: 0.0, b_max: 1.0, clip: true}"
        )
    if train:
        # volumes are (z, y, x): axis 2 is left-right
        lines.append("          - {name: RandomFlip3D, keys: [data, fg_mask], prob: 0.5, axis_prob: 1.0, axes: [2]}")
        lines.append(
            "          - {name: RandomZoom3D, keys: [data, fg_mask], prob: 0.5, "
            "scale: [0.85, 1.15], mask_keys: [fg_mask]}"
        )
    return "\n".join(lines) if lines else "          []"


def _dataset_entry(name: str, root: str, split: str, backbone: str, **extra: str | None) -> str:
    size = _size(backbone)
    body = [
        f"      - name: {name}",
        f"        data_root: {root}",
        f"        split: {split}",
        f"        target_size: [{size[0]}, {size[1]}, {size[2]}]",
        f"        orientation: {ORIENTATION[backbone]}",
    ]
    if backbone == "tapct":
        body.append("        keep_native_depth: true")
    if backbone == "spectre":
        body += ["        target_spacing: [0.5, 0.5, 1.0]", "        crop_mode: center"]
    if backbone == "jolia":
        body += ["        target_spacing: [1.5, 1.5, 1.5]", "        crop_mode: center"]
    body += [f"        {key}: {value}" for key, value in extra.items() if value is not None]
    body += ["        transform:", _transforms(backbone, split == "train")]
    return "\n".join(body)


def _cvpr26_entries(split: str, backbone: str, only: str | None) -> tuple[list[str], list[str]]:
    """Dataset entries of CVPR26 and the cohort of each (AMOS, COVID-CTset, LUNA25)."""
    specs = [("amos_cls", _site("FM_DATA_AMOS"), f, "amos") for f in (AMOS_FINDINGS if only else AMOS_FINDINGS[:1])]
    specs.append(("covid_ct_cls", _site("FM_DATA_COVID"), "covid", "covid_ct"))
    specs.append(("luna25_cls", _site("FM_DATA_LUNA"), "lung_nodule_malignancy", "luna25"))
    entries, cohorts = [], []
    for name, root, target, cohort in specs:
        if only is not None and target != only:
            continue
        extra: dict[str, str | None] = {"target": target}
        if only is None and name == "amos_cls":
            # one row per AMOS case with all 15 findings (masked where a finding is not annotated)
            extra["targets"] = "[" + ", ".join(AMOS_FINDINGS) + "]"
        extra["val_split_mode"] = "per_case"  # one selection / held-out assignment per case, shared by all labels
        extra["use_fg_masks"] = "false" if name == "amos_cls" else None
        extra["fg_mask_channels"] = "0"
        if only is not None:
            extra["single_task_label_vec"] = "true"
        entries.append(_dataset_entry(name, root, split, backbone, **extra))
        cohorts.append(cohort)
    return entries, cohorts


def _table_entries(dataset: str, split: str, backbone: str, label: str | None) -> list[str]:
    spec = DATASETS[dataset]
    extra = {"labels_csv": spec["labels_csv"], "target": label}
    return [_dataset_entry(spec["name"], _site(spec["keys"][0]), split, backbone, **extra)]


def _model(backbone: str, method: str, num_labels: int) -> str:
    spec = METHODS[method]
    lora = ["  lora_r: 16", "  lora_alpha: 32.0", "  lora_dropout: 0.1"]
    lines = ["model:"]
    if backbone == "spectre":
        lines += [
            "  name: spectre_cls",
            "  pretrained_name: cclaess/SPECTRE-Large",
            f"  num_tasks: {num_labels}",
            f"  training_mode: {spec['mode']}",
            "  feature_mode: combiner",
            "  input_axes: xyz",
            "  max_crops_per_forward: 16",
            "  max_train_crops: 8",
            f"  head_type: {spec['head']}",
            "  head_dropout: 0.2",
            "  trust_remote_code: true",
        ]
        if spec["adapt_attention"]:
            lines += lora + [
                "  lora_target_names: [q, kv]",
                "  lora_include_pattern: '(backbone\\.blocks\\.|feature_combiner\\.)'",
            ]
    elif backbone == "tapct":
        lines += [
            "  name: tapct_cls",
            "  pretrained_name: fomofo/tap-ct-b-3d",
            f"  num_tasks: {num_labels}",
            f"  training_mode: {spec['mode']}",
            "  feature_mode: multi_crop_cls",
            "  cover_full_volume: true",
            "  max_train_windows: 32",
            "  sw_overlap: 0.75",
            "  sw_batch_size: 16",
            "  roi_size: [12, 224, 224]",
            f"  head_type: {spec['head']}",
            "  head_dropout: 0.2",
            "  normalize_input: true",
            "  trust_remote_code: true",
        ]
        if spec["adapt_attention"]:
            lines += lora + ["  lora_target_names: [qkv]"]
        lines.append("  multi_crop_abmil: false")
    else:
        lines += [
            "  name: jolia_cls",
            f"  pretrained_name: {SITE.get('FM_JOLIA_WEIGHTS', 'raidium/Jolia')}",
            "  modality: abdomen_ct",
            f"  num_tasks: {num_labels}",
            f"  training_mode: {spec['mode']}",
            # the attentive probe reads the token grid, the linear head the pooled embedding
            f"  feature_mode: {'spatial' if spec['head'] == 'attention' else 'pooled'}",
            f"  head_type: {spec['head']}",
            "  hidden_dim: 576",
            "  head_dropout: 0.2",
            "  normalize_input: true",
            "  ct_window_type: all",
            "  hu_floor: -1024.0",
            "  swap_hw: true",
            "  trust_remote_code: true",
        ]
        if spec["adapt_attention"]:
            lines += lora + ["  lora_target_names: [q, kv]", "  lora_include_pattern: 'atlas_models\\.'"]
    if spec["backbone_lr"] is not None:
        lines += [
            f"  backbone_lr: {spec['backbone_lr']}",
            f"  head_lr: {spec['head_lr']}",
            f"  backbone_weight_decay: {spec['backbone_wd']}",
            f"  head_weight_decay: {spec['head_wd']}",
        ]
    if spec.get("layer_decay") is not None:
        lines.append(f"  backbone_layer_decay: {spec['layer_decay']}")
    return "\n".join(lines)


_POS_WEIGHT_CACHE: dict[tuple[str, str], float] = {}


def _pos_weight(dataset: str, label: str) -> float:
    """Negatives / positives of the label on the training split (clamped)."""
    if (dataset, label) not in _POS_WEIGHT_CACHE:
        import pandas as pd

        if dataset == "amos_covid_luna":
            key = {"covid": "FM_DATA_COVID", "lung_nodule_malignancy": "FM_DATA_LUNA"}.get(label, "FM_DATA_AMOS")
            df = pd.read_csv(f"{_site(key)}/labels/{label}.csv")
        else:
            spec = DATASETS[dataset]
            df = pd.read_csv(f"{_site(spec['keys'][0])}/{spec['labels_csv']}")
        y = pd.to_numeric(df.loc[df["split"] == "train", label], errors="coerce").dropna()
        pos, neg = int((y == 1).sum()), int((y == 0).sum())
        if pos == 0 or neg == 0:
            raise ValueError(f"{dataset}:{label} has {pos} positives / {neg} negatives on train")
        _POS_WEIGHT_CACHE[(dataset, label)] = float(min(POS_WEIGHT_MAX, max(POS_WEIGHT_MIN, neg / pos)))
    return _POS_WEIGHT_CACHE[(dataset, label)]


def render_config(dataset: str, backbone: str, mode: str, method: str, label: str | None) -> str:
    spec = DATASETS[dataset]
    method_spec = METHODS[method]
    seed = SEED_MODES.get(mode)
    if seed is not None:
        mode = "joint"  # a seed repeat is the all-label config; only the run folder and the seed differ
    if (mode == "pertask") != (label is not None):
        raise ValueError("pertask needs a label; all-label modes take label=None")
    labels = [label] if label is not None else list(spec["labels"])
    accum = method_spec.get("accum", 1)  # cases per optimizer step
    steps = NUM_CASES // accum  # the learning-rate schedule counts optimizer steps
    warmup = max(1, int(round(0.1 * steps)))
    val_every = VAL_EVERY_PAIR.get((dataset, backbone), VAL_EVERY)

    sampler = ""
    if dataset == "amos_covid_luna":
        train_entries, cohorts = _cvpr26_entries("train", backbone, label)
        val_entries = _cvpr26_entries("val", backbone, label)[0] + _cvpr26_entries("test", backbone, label)[0]
        metric_names = [n for n in CVPR26_LABELS if label is None or n.split(":", 1)[1] == label]
        if label is None:
            weights = ", ".join(f"{CVPR26_SAMPLING[c]:.4f}" for c in cohorts)
            sampler = f"\n    infinite_sampler_weights: [{weights}]"
    else:
        train_entries = _table_entries(dataset, "train", backbone, label)
        val_entries = _table_entries(dataset, "val", backbone, label) + _table_entries(dataset, "test", backbone, label)
        metric_names = labels
    names = "\n".join(f"        - {name}" for name in metric_names)
    pos_weights = ", ".join(f"{_pos_weight(dataset, name):.3f}" for name in labels)
    # SPECTRE inputs are 512 x 512 x 256 float32 (256 MB each); pinning them can exceed the locked-memory limit
    pin = "false" if backbone == "spectre" else "true"
    header = (
        f"# classification {dataset} {backbone} {mode} {method}" + (f" {label}" if label else "")
        + f"\n# {steps} optimizer steps x {accum} case(s) per step = {NUM_CASES} training cases"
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
    input_key: data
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
  num_iterations: {NUM_CASES}
  gradient_clipping: {method_spec.get('clip', 0.0)}
  gradient_accumulation_steps: {accum}
  data:
    training_datasets:
{chr(10).join(train_entries)}
    validation_datasets:
{chr(10).join(val_entries)}{sampler}
    training_dataloader: {{name: dataloader, batch_size: 1, num_workers: 8, pin_memory: {pin}}}
    validation_dataloaders:
      - {{name: dataloader, batch_size: 1, num_workers: 8, pin_memory: {pin}}}
  validation_settings:
    validation_interval: {val_every}
    compute_losses: false
    metrics:
      - name: cvpr26_joint_eval
        display_name: val_avg_balanced_accuracy_auroc
        optimize_balanced_threshold: false
        task_names:
{names}
        arg_bindings: {{predictions: probabilities, targets: label_vec, label_mask: label_mask}}
  losses:
    - name: multilabel_bce
      multiplier: 1.0
      reduction: sum_tasks_mean_batch
      pos_weight_list: [{pos_weights}]
      arg_bindings: {{pred: logits, target: label_vec, label_mask: label_mask}}
{_model(backbone, method, len(labels))}
hooks:
  validation_case_json:
    name: validation_case_json
    output_dir: val_case_metrics
    write_csv: true
    write_json: false
  logging:
    name: logging
    log_interval: 5
    log_metrics: true
  tb_logger:
    name: tensorboard_logging
    log_interval: 20
    log_metrics: true
  checkpoint_hook:
    name: checkpoint
    save_interval: {SAVE_EVERY}
    save_best: true
    monitor_metric: val/metric/val_auroc
    mode: max
    trainable_only: true
    max_checkpoints: 2
    best_metrics:
      - val/metric/val_auroc
"""


def main() -> None:
    ap = argparse.ArgumentParser(description="Write the YAML configs of the classification experiments.")
    ap.add_argument("--env", type=Path, default=DEFAULT_ENV, help="site paths file (KEY=value lines)")
    ap.add_argument("--out-root", type=Path, default=HERE, help="where the config tree is written")
    ap.add_argument("--only", default=None, help="regex on 'dataset/backbone/mode/method/<label|config>'")
    ap.add_argument("--list", action="store_true", help="print the run names and write nothing")
    args = ap.parse_args()
    only = re.compile(args.only) if args.only else None
    runs = [r for r in paper_runs() if only is None or only.search(run_name(r))]
    if args.list:
        print("\n".join(run_name(r) for r in runs))
        return
    SITE.update(load_site_env(args.env))
    skipped: list[str] = []
    n = 0
    for run in runs:
        unset = [k for k in DATASETS[run[0]]["keys"] if k not in SITE]
        if unset:
            msg = f"{run[0]}: {', '.join(unset)} unset"
            if msg not in skipped:
                skipped.append(msg)
            continue
        path = args.out_root / f"{run_name(run)}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_config(*run))
        n += 1
    print(f"wrote {n} configs under {args.out_root}")
    for item in skipped:
        print(f"skipped {item}")


if __name__ == "__main__":
    main()
