# Beyond the Linear Probe

Code for *Beyond the Linear Probe: Three Dimensions of Foundation Model Transfer for Multi-Label 3D Computed
Tomography* (under review for MIDL 2027).

![Overview](assets/fig_overview.png)

The paper transfers pretrained 3D CT encoders to multi-label classification and segmentation datasets and varies one
choice at a time:

* Q1, representation adaptation: which encoder weights are trained (frozen, LoRA, attention-only fine-tuning, full
  fine-tuning).
* Q2, head expressivity: a linear head or an expressive head (an attentive probe in classification, a multi-depth
  decoder in segmentation).
* Q3, task specialization: one model per label or structure, or one model for all of them.

It does so for three encoders, [TAP-CT](https://huggingface.co/fomofo/tap-ct-b-3d),
[SPECTRE](https://huggingface.co/cclaess/SPECTRE-Large) and [Jolia](https://huggingface.co/raidium/Jolia), on five
classification and five segmentation datasets. This repository holds the code to train every model of the paper
(1081 runs) and to recompute the numbers of its tables and figures. The results themselves are in the paper.

## Contents

```
ctfm/                       training code: models, datasets, trainer, losses, metrics
experiments/
  paths.env.example         where your data and runs are (copy to experiments/paths.env)
  run.py                    trains generated configs one after the other on one GPU
  classification/
    generate.py             writes one YAML config per classification run of the paper
    splits/                 case identifiers and split of every classification dataset
    submit_batched.sh       the same runs as SLURM jobs
  segmentation/
    generate.py             writes one YAML config per segmentation run of the paper
    manifests/              image path, label path and split of every segmentation case
    evaluate_checkpoint.py  held-out evaluation of TotalSegmentator runs at their selected checkpoint
    submit_batched.sh       the same runs as SLURM jobs
    build_manifests.py, totalseg_classes.py, totalseg_labelmaps.py
  data_prep/                RSNA19 ICH conversion and subset, check of the paths in paths.env
analysis/                   recomputes the paper's numbers from the finished runs
```

## Installation

Python 3.11 to 3.13. Install PyTorch for your CUDA version first (see pytorch.org), then this package:

```bash
git clone git@github.com:NKI-AI/beyond_the_linear_probe.git
cd beyond_the_linear_probe
conda create -n beyond-the-linear-probe python=3.12
conda activate beyond-the-linear-probe
pip install torch                # the build for your CUDA version
pip install -e .                 # or pin the versions we used: pip install -r requirements.txt && pip install -e .
```

The encoders are downloaded from Hugging Face the first time they are used:

* TAP-CT: `fomofo/tap-ct-b-3d`.
* SPECTRE: `cclaess/SPECTRE-Large`, with the `spectre-fm` package (installed with this one).
* Jolia: `raidium/Jolia`. Access is gated: accept the terms on its Hugging Face page and log in with
  `hf auth login`, or download it and set `FM_JOLIA_WEIGHTS` in `paths.env` to the local copy.

## Data

All datasets are public. Download them from their original sources, then write down where they are:

```bash
cp experiments/paths.env.example experiments/paths.env   # then edit the FM_DATA_* lines and FM_SAVE_ROOT
python experiments/data_prep/check_assets.py             # reports missing folders and files
```

The comment next to each `FM_DATA_*` key in `paths.env.example` gives the layout the code reads. `FM_SAVE_ROOT` is the
folder where the runs are written. The config generators skip a dataset whose key is left empty.

| Dataset | Folder | Labels or structures | Train | Selection | Held-out | Split file (under `experiments/`) |
|---|---|---|---:|---:|---:|---|
| CVPR26: AMOS | `amos_covid_luna` | 15 findings | 1107 | 178 | 178 | `classification/splits/cvpr26/<finding>.csv` |
| CVPR26: COVID-CTset | `amos_covid_luna` | COVID-19 | 308 | 32 | 32 | `classification/splits/cvpr26/covid.csv` |
| CVPR26: LUNA25 | `amos_covid_luna` | nodule malignancy | 1000 | 100 | 100 | `classification/splits/cvpr26/lung_nodule_malignancy.csv` |
| FDG-PET/CT | `fdg` | 4 diagnosis groups | 776 | 116 | 122 | `classification/splits/fdg_petct.csv` |
| RSNA22 C-spine | `rsna2022` | any fracture, C1 to C7 | 1615 | 202 | 202 | `classification/splits/rsna2022.csv` |
| RSNA23 trauma | `rsna2023` | 4 injury labels | 2517 | 315 | 315 | `classification/splits/rsna2023.csv` |
| RSNA19 ICH | `rsna2019_ich` | any + 5 subtypes | 5000 | 3269 | 3264 | `classification/splits/rsna2019_ich.csv` |
| AMOS22 | `amos22` | 15 organs | 200 | 50 | 50 | `segmentation/manifests/amos22.csv` |
| KiTS23 | `kits23` | kidney, tumor, cyst | 343 | 73 | 73 | `segmentation/manifests/kits23.csv` |
| LiTS (MSD Task03) | `lits` | liver, tumor | 91 | 20 | 20 | `segmentation/manifests/lits.csv` |
| MSD Pancreas (Task07) | `msd_pancreas` | pancreas, tumor | 197 | 42 | 42 | `segmentation/manifests/msd_pancreas.csv` |
| TotalSegmentator | `totalseg` | 15 merged structures | 1721 | 109 | 109 | `segmentation/manifests/totalseg.csv` |

Notes on the splits:

* Selection cases pick the checkpoint of a run; held-out cases give the reported numbers. The classification split
  files list each case with its `split` value (`train`, `val`, `test`) and its `role` (`train`, `selection`,
  `held-out`). The label tables the code reads (for example `labels.csv` with a `split` column) combine the labels of
  the original release with these splits.
* CVPR26 is the release of the CVPR 2026 challenge on CT foundation models. Its three datasets are trained together as
  one dataset (`amos_covid_luna`, 17 labels). The code divides the official validation cases into the selection and
  held-out halves by the rank of their sorted case identifiers, so each case has one role for all labels.
* One held-out FDG-PET/CT case (`PETCT_d393ab6c7b`) was not evaluated because its image was missing from our copy.
* RSNA19 ICH: `data_prep/convert_rsna2019_ich_dicom_to_nifti.py` converts the DICOM series to NIfTI (it needs
  `pip install -e ".[data]"`) and `data_prep/build_ich_stratified_table.py` draws the 5000-case training subset.
* The segmentation manifests give each case's image and label path relative to the dataset root and its split (`train`,
  `val` = selection, `test` = held-out). For TotalSegmentator, `segmentation/totalseg_labelmaps.py` merges the released
  masks into the 15 structures of `segmentation/totalseg_classes.py`.

## What the experiments run

![One choice varied at a time](assets/fig_three_dimensions.png)

Every run is one YAML config, named after its place in the study:

```
<dataset>/<backbone>/<mode>/<method>/<config or label>
fdg/tapct/joint/lora_lin/config          TAP-CT, LoRA with the linear head, one model for all FDG-PET/CT labels
fdg/tapct/pertask/lora/MELANOMA          TAP-CT, LoRA with the attentive probe, the model for the label MELANOMA
kits23/spectre/joint/dec/config          SPECTRE, frozen encoder with the decoder, one model for all KiTS23 structures
```

Methods (the `<method>` folder):

| Folder | Encoder | Head | Task |
|---|---|---|---|
| `lin` | frozen | linear | both |
| `attn` | frozen | attentive probe | classification |
| `dec` | frozen | multi-depth decoder | segmentation |
| `lora_lin` | LoRA (rank 16 on the attention projections) | linear | both |
| `attnft_lin` | attention-only fine-tuning | linear | classification |
| `fullft_lin` | full fine-tuning | linear | both |
| `lora`, `attnft`, `fullft` | as the three above | attentive probe or decoder | both (`attnft`: classification) |
| `fullft_lowlr`, `fullft_llrd`, `fullft_accum` | full fine-tuning with a 4x lower encoder learning rate, with layer-wise learning-rate decay, or with 8 cases per step and gradient clipping | attentive probe | classification |
| `attn_lr3e5`, `attn_lr3e4`, `attn_lr1e3` | frozen | attentive probe at learning rate 3e-5, 3e-4 or 1e-3 (default 1e-4) | classification |

Modes (the `<mode>` folder):

| Folder | Models | Training steps |
|---|---|---|
| `joint` | one for all labels or structures | 8000 |
| `joint_lm` | one for all structures of AMOS22 or TotalSegmentator | 24 000 |
| `pertask` | one per label or structure | 8000 each |
| `pertask_cm` | one per structure of AMOS22 or TotalSegmentator, together as many steps as `joint_lm` | 1600 each |
| `joint_s43`, `joint_s44` | `joint` (or `joint_lm`) trained with seed 43 or 44; all other runs use seed 42 | as `joint` (or `joint_lm`) |

In classification a step is one case. In segmentation it is one optimizer step over 4 crops. The learning rates,
weight decays and input settings of every method and backbone are at the top of the two `generate.py` files and in
Appendix A of the paper.

Which runs each part of the paper uses (all under `<dataset>/<backbone>/`; segmentation uses `joint_lm` instead of
`joint` for AMOS22 and TotalSegmentator):

| Paper | Classification | Segmentation |
|---|---|---|
| Q1: Tab. 1, Fig. 4 | `joint/{lin,lora_lin,attnft_lin,fullft_lin}` | `joint/{lin,lora_lin,fullft_lin}` (TAP-CT, SPECTRE) |
| Q1 with the expressive head: Tab. 6 | `joint/{attn,lora,attnft,fullft}` | `joint/{dec,lora,fullft}` |
| Q2: Tab. 2, Fig. 5 | `joint/{lin,attn,lora_lin,lora}` | `joint/{lin,dec,lora_lin,lora}` |
| Q3: Tab. 3, Figs. 7 to 9 | `joint/lora`, `pertask/lora` | `joint/lora`, `pertask/lora` |
| Q3 on the frozen encoder: Tab. 11 | `joint/attn`, `pertask/attn` | `joint/dec`, `pertask/dec` |
| Full fine-tuning settings: Tab. 7 | `joint/{fullft,fullft_lowlr,fullft_llrd,fullft_accum}` | |
| Seeds: Tabs. 8, 9 | `joint{,_s43,_s44}/{lin,lora,attnft,fullft}` | `joint{,_s43,_s44}/{dec,lora,fullft}` |
| Attentive probe learning rate: Tab. 10 | `joint/{attn,attn_lr3e5,attn_lr3e4,attn_lr1e3}` | |
| Training budget: Tab. 12 | | `{joint_lm,pertask,pertask_cm}/{dec,lora,fullft}` |

Jolia has no segmentation model with the linear head and no TotalSegmentator runs. The generators write exactly the
runs of the paper: 499 in classification and 582 in segmentation.

## Tutorials

All commands run from the repository root, after the installation and `experiments/paths.env` above.

### 1. Train one model

Write the config of one run and train it on one GPU:

```bash
python experiments/classification/generate.py --only '^fdg/tapct/joint/lora_lin/'
python experiments/run.py experiments/classification/fdg/tapct/joint/lora_lin/config.yaml
```

`generate.py --only` takes a regular expression on the run name and writes the matching configs to
`experiments/classification/<run name>.yaml` (`--list` prints the names and writes nothing). `run.py` prints and runs
the training command (`python ctfm/train.py --config ... --save-dir ... --experiment-name ...`). The run is written to
`<FM_SAVE_ROOT>/fdg/tapct/joint/lora_lin/config/`:

```
checkpoints/best/                       the checkpoint with the best selection AUROC, and its iteration
checkpoints/model_8000.pt               the last checkpoint
val_case_metrics/iter_<iteration>/      per-case outputs of every validation (logits.csv; dice.csv in segmentation)
logs/                                   training log and metrics.json
```

A run validates on the selection and held-out cases every 1000 training cases in classification (every 2000 for
SPECTRE on RSNA19 ICH) and every 1000 optimizer steps in segmentation (every 200 for `pertask_cm`). The reported
number of a run is its held-out value at the selected checkpoint.

### 2. Reproduce one comparison

For example Q1 (encoder adaptation with the linear head) on KiTS23 with TAP-CT:

```bash
python experiments/segmentation/generate.py --only '^kits23/tapct/joint/(lin|lora_lin|fullft_lin)/'
python experiments/run.py experiments/segmentation/kits23/tapct/joint
python analysis/paper_numbers.py --runs <FM_SAVE_ROOT> --out results/
```

`run.py` takes config files or folders and trains them one after the other; `--only <regex>` narrows a folder down,
and `--dry-run` prints the commands without running them. A finished run is skipped and a stopped run is resumed from
its last checkpoint, so the same command can be repeated. The analysis then writes the dataset means and the
differences with their bootstrap intervals for the runs it finds (`results/pair_means.csv`, `results/pair_diffs.csv`);
tables whose runs are missing are skipped.

Per-label runs work the same way, for example the per-structure LoRA models of KiTS23:

```bash
python experiments/segmentation/generate.py --only '^kits23/tapct/pertask/lora/'
python experiments/run.py experiments/segmentation/kits23/tapct/pertask/lora      # kidney, tumor, cyst
```

### 3. Run all experiments

Generate all configs:

```bash
python experiments/classification/generate.py     # 499 configs
python experiments/segmentation/generate.py       # 582 configs
```

On one machine, `python experiments/run.py experiments/classification experiments/segmentation` trains them all in
turn. On a SLURM cluster, set the `FM_SLURM_*`, `FM_PROJECT`, `FM_CONDA_SH` and `FM_CONDA_ENV` lines of `paths.env`
and submit:

```bash
bash experiments/classification/submit_batched.sh --dry-run     # writes and lists the job files, submits nothing
bash experiments/classification/submit_batched.sh               # submits; 6 runs per job by default (--per-job N)
bash experiments/segmentation/submit_batched.sh
```

The jobs use the same commands and run folders as `run.py`. They skip finished runs and resume stopped ones, so the
scripts can be submitted again after a time limit. `--methods`, `--datasets`, `--only` and `--exclude` choose a
subset; the header of `experiments/classification/submit_batched.sh` lists all options.

### 4. TotalSegmentator

TotalSegmentator runs validate on the selection cases only while training. Their configs have an `eval/` copy next to
them that also includes the held-out cases; after training, `run.py` and the SLURM jobs evaluate the selected
checkpoint with it. By hand:

```bash
python experiments/segmentation/evaluate_checkpoint.py \
    --yaml experiments/segmentation/totalseg/tapct/joint_lm/lora/eval/config.yaml \
    --exp <FM_SAVE_ROOT>/seg/totalseg/tapct/joint_lm/lora/config --scratch /tmp/test_eval --force
```

This writes the held-out `dice.csv` that the analysis reads. Before training, merge the released masks into the 15
structures with `experiments/segmentation/totalseg_labelmaps.py`.

### 5. Recompute the numbers of the paper

After all runs have finished:

```bash
python analysis/paper_numbers.py --runs <FM_SAVE_ROOT> --out results/ --workers 8
```

This prints the result tables of the paper and writes them, with the bootstrap intervals behind the figures, to CSV files in
`results/`. It runs on a CPU. `analysis/README.md` describes the statistics and each output file.

## Citation

```bibtex
@misc{yiasemis2026beyond,
  title  = {Beyond the Linear Probe: Three Dimensions of Foundation Model Transfer for Multi-Label {3D} Computed Tomography},
  author = {Yiasemis, George and Matisan, Razvan-Andrei and Snoek, Cees G. M. and Teuwen, Jonas},
  year   = {2026},
  note   = {Under review for Medical Imaging with Deep Learning (MIDL) 2027},
  url    = {https://github.com/NKI-AI/beyond_the_linear_probe}
}
```

## License

Apache License 2.0 (`LICENSE`). The `ctfm` package is a reduced copy of the AI for Oncology foundation-model framework
(see `NOTICE`).
