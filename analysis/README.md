# Recomputing the numbers of the paper

```bash
python analysis/paper_numbers.py --runs <FM_SAVE_ROOT> --out <output folder> [--workers 8]
```

The script reads the finished run folders, recomputes every value of the paper's tables and figures, prints the
tables to the screen and to `summary.txt`, and writes the CSV files below. It needs numpy, pandas and scipy and runs on
a CPU. All resampling uses fixed seeds, so a second run writes the same files.

## Run folders

`--runs` is the run root of `experiments/paths.env` (`FM_SAVE_ROOT`), laid out as the submit scripts write it:

```
<root>/<dataset>/<backbone>/<mode>/<method>/config/          one model for all labels (classification)
<root>/<dataset>/<backbone>/<mode>/<method>/<label>/<label>/  one model per label
<root>/seg/<dataset>/<backbone>/<mode>/<method>/...           the same for segmentation
```

From each run the script reads only small files: `checkpoints/best/best_val_metric_val_<auroc|dice>.txt` (the selected
iteration), `checkpoints/last_checkpoint.txt` and the first file in `logs/` (to check that training reached its last
iteration), and the per-case outputs at the selected iteration, `val_case_metrics/iter_<iteration>/logits.csv`
(classification) or `dice.csv` (segmentation). A run that lacks one of them, or that stopped early, is listed in
`runs.csv` with the reason in the column `note` and left out. TotalSegmentator runs must first be evaluated on the
held-out split with `experiments/segmentation/evaluate_checkpoint.py` (the SLURM jobs do this after training).

## Statistics

* Classification: the AUROC of a label is the Mann-Whitney statistic with midranks (ties count one half), computed from
  the stored probabilities. Segmentation: the Dice of a structure is the mean over the held-out cases in which it is
  counted (`valid` in `dice.csv`).
* The value of a model on a dataset is the mean over its labels or structures. A model enters a table only when it has
  a held-out value for every label of the dataset.
* Intervals are 95% percentile-bootstrap intervals with 4000 resamples of the held-out cases of the dataset. Every
  label, model and backbone of a dataset uses the same resampled cases; labels are not resampled, and neither are
  training seeds. A resample in which a classification label has only one class is left out of the mean of that label.
* The selected checkpoint of a run is the one with the highest mean selection AUROC or Dice (the trainer records it in
  `checkpoints/best`). `--check-selection` recomputes the selection value of every stored validation and writes the
  first iteration with the best value to `runs.csv`, next to the recorded one.

## Output files

| File | Contents |
|---|---|
| `runs.csv` | every run folder found: task, backbone, dataset, mode, method, seed, label, selected iteration, note |
| `run_labels.csv` | one row per run and label: selection and held-out value, cases per split |
| `dataset_means.csv` | one row per model: mean over the labels of the dataset (all modes and seeds) |
| `pair_means.csv` | the same with bootstrap intervals, for the models of Tables 1 to 3, 6 and 11 (seed 42) |
| `pair_diffs.csv` | differences between two models of a backbone-dataset pair with intervals (Figs. 4, 5 and 7) |
| `label_modes.csv` | per label: per-label and all-label model and their difference (Figs. 8 and 9) |
| `seeds.csv` | all-label models over seeds 42, 43 and 44 (Tables 8 and 9) |
| `fullft_settings.csv` | alternative settings of full fine-tuning (Table 7) |
| `attn_lr.csv` | learning rates of the attentive probe (Table 10) |
| `summary.txt` | the printed tables, including the training budget in segmentation (Table 12) |

In `pair_diffs.csv`, `question` is Q1, Q2 or Q3 and `comparison` names the two models (`a - b`); `value`, `lo` and
`hi` are the difference and its interval, and `n_labels` the number of labels averaged. Method names are those of the
config folders (see the table in the main README).
