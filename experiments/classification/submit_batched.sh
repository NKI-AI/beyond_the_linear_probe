#!/bin/bash
# Pack generated experiment configs into multi-run SLURM jobs (segmentation: ../segmentation/submit_batched.sh).
#
#   bash submit_batched.sh                           # every generated classification config
#   bash submit_batched.sh --dry-run --methods "lin lora"   # write the job files of a subset, submit nothing
#   --env FILE            site paths (default: ../paths.env; see ../paths.env.example)
#   --datasets d1,d2      restrict/order cohorts (default: all, AMOS first)
#   --methods "m1 m2"     restrict methods (default: all methods of the paper)
#   --exclude REGEX       skip YAMLs whose path relative to --root matches (e.g. 'spectre/[^/]+/lin/')
#   --only REGEX          keep only YAMLs whose path relative to --root matches
#   --per-job N           runs per SLURM job (default 6)
#   --hours-per-run H     wall budget per run (default 10; wall = min(168h, N*H))
#   --dry-run             write manifest/chunks/sbatch files only
#   --no-skip-done        re-queue runs that already have their final checkpoint
#   --include-missing-data  queue runs even if a data_root in the YAML does not exist
#   --root DIR            YAML tree to walk (default: the directory of this script)
#   --save-subdir NAME    run root becomes <FM_SAVE_ROOT>/NAME (segmentation uses 'seg')
#   --all-methods "m1 m2" / --backbones "b1 b2" / --modes "m1 m2"   tree levels to walk, in this order
#   --job-prefix P        SLURM job names are <P>_<partition>_<ts>_<idx> (default cls)
#
# Site values come from paths.env: FM_PROJECT, FM_SAVE_ROOT (run root), FM_CONDA_SH,
# FM_CONDA_ENV, FM_SLURM_ACCOUNT, FM_SLURM_PARTITIONS (partition[:qos],... round-robin),
# FM_SLURM_CPUS, FM_SLURM_MEM. Regenerate the YAMLs (generate.py) after editing it.
#
# Each run is resumed from its last periodic checkpoint when one exists
# (--resume-training), so re-submitting after a wall-time kill continues
# instead of restarting. Finished runs (final model_<N>.pt present) are skipped
# in the job itself as well, so a chunk can be re-submitted verbatim.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$SCRIPT_DIR"
ENV_FILE="$SCRIPT_DIR/../paths.env"
SAVE_SUBDIR=""
ALL_METHODS="lin attn lora attnft fullft lora_lin attnft_lin fullft_lin fullft_lowlr fullft_llrd fullft_accum attn_lr3e5 attn_lr3e4 attn_lr1e3"
BACKBONES="tapct spectre jolia"
MODES="joint pertask joint_s43 joint_s44"
JOB_PREFIX="cls"
PER_JOB=6
HOURS=10
DRY_RUN=0
SKIP_DONE=1
INCLUDE_MISSING=0
DATASETS="amos_covid_luna,fdg,rsna2023,rsna2022,rsna2019_ich"
METHODS=""
EXCLUDE=""
ONLY=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --env) ENV_FILE="$2"; shift 2 ;;
    --methods) METHODS="$2"; shift 2 ;;
    --exclude) EXCLUDE="$2"; shift 2 ;;
    --only) ONLY="$2"; shift 2 ;;
    --datasets) DATASETS="$2"; shift 2 ;;
    --per-job) PER_JOB="$2"; shift 2 ;;
    --hours-per-run) HOURS="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --no-skip-done) SKIP_DONE=0; shift ;;
    --include-missing-data) INCLUDE_MISSING=1; shift ;;
    --root) ROOT="$(cd "$2" && pwd)"; shift 2 ;;
    --save-subdir) SAVE_SUBDIR="$2"; shift 2 ;;
    --all-methods) ALL_METHODS="$2"; shift 2 ;;
    --backbones) BACKBONES="$2"; shift 2 ;;
    --modes) MODES="$2"; shift 2 ;;
    --job-prefix) JOB_PREFIX="$2"; shift 2 ;;
    -h|--help) sed -n '2,30p' "$0"; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

[[ -f "$ENV_FILE" ]] || { echo "missing $ENV_FILE (copy paths.env.example and fill it in)" >&2; exit 1; }
set -a; source "$ENV_FILE"; set +a
for key in FM_PROJECT FM_SAVE_ROOT FM_CONDA_SH FM_CONDA_ENV FM_SLURM_ACCOUNT FM_SLURM_PARTITIONS; do
  [[ -n "${!key:-}" ]] || { echo "$ENV_FILE: $key is not set" >&2; exit 1; }
done
PROJECT="$FM_PROJECT"
SAVE_ROOT="${FM_SAVE_ROOT%/}"
[[ -n "$SAVE_SUBDIR" ]] && SAVE_ROOT="${SAVE_ROOT}/${SAVE_SUBDIR}"
CONDA_SH="$FM_CONDA_SH"
CONDA_ENV="$FM_CONDA_ENV"
ACCOUNT="$FM_SLURM_ACCOUNT"
CPUS="${FM_SLURM_CPUS:-16}"
MEM="${FM_SLURM_MEM:-120G}"
IFS=',' read -r -a PARTITIONS <<< "$FM_SLURM_PARTITIONS"   # each entry: partition[:qos]

METHOD_ORDER="$ALL_METHODS"
if [[ -n "$METHODS" ]]; then
  for m in $METHODS; do
    [[ " $METHOD_ORDER " == *" $m "* ]] || { echo "--methods: unknown method $m ($METHOD_ORDER)" >&2; exit 1; }
  done
  METHOD_ORDER="$METHODS"
fi

JOB_ROOT="${SAVE_ROOT}/batched"
CHUNK_DIR="${JOB_ROOT}/chunks"
LOG_DIR="${JOB_ROOT}/logs"
mkdir -p "$CHUNK_DIR" "$LOG_DIR"
TS="$(date +%Y%m%d_%H%M%S)"
# Two submissions in the same second would write the same chunk files; take a timestamp no earlier submission has used.
while [[ -e "${JOB_ROOT}/manifest_${TS}.txt" ]] || compgen -G "${CHUNK_DIR}/chunk_${TS}_*" > /dev/null; do
  sleep 1
  TS="$(date +%Y%m%d_%H%M%S)"
done
MANIFEST="${JOB_ROOT}/manifest_${TS}.txt"

_yaml_value() {  # _yaml_value <file> <key>  → first "  key: value" at trainer/model indent
  grep -m1 -E "^[[:space:]]+$2:" "$1" | awk '{print $2}'
}

_missing_data_root() {
  local yaml="$1" root
  while read -r root; do
    [[ -z "$root" ]] && continue
    if [[ ! -e "$root" ]]; then echo "$root"; return 0; fi
  done < <(grep -E '^[[:space:]]*data_root:' "$yaml" | awk '{print $2}' | sort -u)
  return 1
}

: > "$MANIFEST"
kept=0; skipped_done=0; skipped_data=0; skipped_excluded=0
IFS=',' read -r -a DS_LIST <<< "$DATASETS"
for ds in "${DS_LIST[@]}"; do
  for bb in $BACKBONES; do
    for mode in $MODES; do
      for method in $METHOD_ORDER; do
        dir="$ROOT/$ds/$bb/$mode/$method"
        [[ -d "$dir" ]] || continue
        while IFS= read -r yaml; do
          [[ -z "$yaml" ]] && continue
          name="$(basename "$yaml" .yaml)"
          rel="${yaml#"$ROOT"/}"; stem="${rel%.yaml}"
          if [[ -n "$EXCLUDE" ]] && [[ "$rel" =~ $EXCLUDE ]]; then skipped_excluded=$((skipped_excluded + 1)); continue; fi
          if [[ -n "$ONLY" ]] && ! [[ "$rel" =~ $ONLY ]]; then skipped_excluded=$((skipped_excluded + 1)); continue; fi
          [[ "$name" == "config" ]] && stem="$(dirname "$stem")"
          save="${SAVE_ROOT}/${stem}"
          exp="${save}/${name}"
          final="$(_yaml_value "$yaml" num_iterations)"
          if [[ "$INCLUDE_MISSING" -eq 0 ]] && missing="$(_missing_data_root "$yaml")"; then
            skipped_data=$((skipped_data + 1)); continue
          fi
          if [[ "$SKIP_DONE" -eq 1 && -f "$exp/checkpoints/model_${final}.pt" ]]; then
            skipped_done=$((skipped_done + 1)); continue
          fi
          printf '%s\t%s\n' "$yaml" "$save" >> "$MANIFEST"
          kept=$((kept + 1))
        done < <(find "$dir" -maxdepth 1 -name '*.yaml' | sort)
      done
    done
  done
done

echo "queued=$kept  skip_done=$skipped_done  skip_missing_data=$skipped_data  skip_excluded=$skipped_excluded"
echo "Manifest: $MANIFEST"
if [[ "$kept" -eq 0 ]]; then echo "Nothing to submit."; exit 0; fi

split -l "$PER_JOB" -d -a 3 --additional-suffix=.txt "$MANIFEST" "$CHUNK_DIR/chunk_${TS}_"
mapfile -t CHUNKS < <(find "$CHUNK_DIR" -name "chunk_${TS}_*.txt" | sort)
echo "Chunks: ${#CHUNKS[@]} (per-job=$PER_JOB)"

submit_one() {
  local chunk="$1" partition="$2" qos="$3" idx="$4"
  local n_runs wall_h job_name sbatch_path qos_line=""
  n_runs=$(wc -l < "$chunk")
  wall_h=$((n_runs * HOURS)); [[ "$wall_h" -gt 168 ]] && wall_h=168
  job_name="${JOB_PREFIX}_${partition}_${TS}_${idx}"
  sbatch_path="${CHUNK_DIR}/${job_name}.sbatch"
  [[ -n "$qos" ]] && qos_line="#SBATCH --qos=${qos}"
  cat > "$sbatch_path" <<EOS
#!/bin/bash
#SBATCH --job-name=${job_name}
#SBATCH --account=${ACCOUNT}
#SBATCH --partition=${partition}
${qos_line}
#SBATCH --gpus=1
#SBATCH --cpus-per-task=${CPUS}
#SBATCH --mem=${MEM}
#SBATCH --time=${wall_h}:00:00
#SBATCH --output=${LOG_DIR}/%x_%j.out
#SBATCH --error=${LOG_DIR}/%x_%j.err
set -uo pipefail
cd "${PROJECT}"
source "${CONDA_SH}"
conda activate "${CONDA_ENV}"
export PYTHONPATH="${PROJECT}:\${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

CHUNK="${chunk}"
status=0
# Runs whose YAML has a sibling eval/<name>.yaml validate on the selection split only while training; the held-out
# split is evaluated once afterwards, at the selected checkpoint, by segmentation/evaluate_checkpoint.py with that eval YAML
# (val + test), which writes the same per-case dice.csv a both-splits run would. test_eval_done.txt marks it done.
test_eval() {
  local yaml="\$1" save="\$2" name="\$3" exp="\$2/\$3"
  local ev="\$(dirname "\$yaml")/eval/\$name.yaml"
  [[ -f "\$ev" ]] || return 0
  [[ -f "\$exp/test_eval_done.txt" ]] && { echo "TESTEVAL-SKIP \$name (done)"; return 0; }
  echo "TESTEVAL \$name \$(date -Is)"
  if python experiments/segmentation/evaluate_checkpoint.py --yaml "\$ev" --exp "\$exp" --scratch "\$save/.test_eval" --force --tol 5e-3 | tee "\$exp/test_eval.log"; then
    tail -1 "\$exp/test_eval.log" > "\$exp/test_eval_done.txt"; rm -rf "\$save/.test_eval"
    echo "TESTEVAL-OK \$name"
  else
    echo "TESTEVAL-FAIL \$name"; status=1
  fi
}
while IFS=\$'\t' read -r yaml save; do
  [[ -z "\${yaml:-}" ]] && continue
  name=\$(basename "\$yaml" .yaml)
  exp="\$save/\$name"
  final=\$(grep -m1 -E '^[[:space:]]+num_iterations:' "\$yaml" | awk '{print \$2}')
  echo "========== RUN \$name \$(date -Is) =========="
  echo "config=\$yaml"
  echo "save=\$save"
  if [[ -f "\$exp/checkpoints/model_\${final}.pt" ]]; then
    echo "SKIP \$name \$yaml (final checkpoint present)"
    test_eval "\$yaml" "\$save" "\$name"
    continue
  fi
  extra=()
  # seed repeats carry their seed in a "# seed: N" header line (modes joint_s43 and joint_s44); every other run uses 42
  seed=\$(grep -m1 -E '^# seed: [0-9]+' "\$yaml" | awk '{print \$3}')
  [[ -n "\$seed" ]] && extra+=(--seed "\$seed") && echo "SEED \$seed"
  if [[ -f "\$exp/checkpoints/last_checkpoint.txt" ]]; then
    echo "RESUME \$name from \$(cat "\$exp/checkpoints/last_checkpoint.txt")"
    extra+=(--resume-training)
  fi
  mkdir -p "\$save"
  if python ctfm/train.py \\
      --config "\$yaml" \\
      --save-dir "\$save" \\
      --experiment-name "\$name" \\
      --device cuda \\
      --precision bf16-mixed \\
      --strategy ddp_find_unused_parameters_true \\
      --num-devices 1 \\
      --num-nodes 1 \${extra[@]+"\${extra[@]}"}; then
    echo "OK \$name \$yaml"
    test_eval "\$yaml" "\$save" "\$name"
  else
    echo "FAIL \$name \$yaml"
    status=1
  fi
done < "\$CHUNK"
echo "========== CHUNK DONE status=\$status \$(date -Is) =========="
exit \$status
EOS
  sed -i '/^$/d' "$sbatch_path"
  chmod +x "$sbatch_path"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "DRY $partition${qos:+/$qos} runs=$n_runs wall=${wall_h}h $sbatch_path"
  else
    jid=$(sbatch --parsable "$sbatch_path")
    echo "SUBMITTED $jid $partition${qos:+/$qos} runs=$n_runs wall=${wall_h}h $(basename "$chunk")"
    printf '{"jid":"%s","name":"%s","partition":"%s","cpus":%s,"mem":"%s","chunk":"%s","n_runs":%d,"submitted_at":"%s","state":"SUBMITTED","save_root":"%s"}\n' \
      "$jid" "$job_name" "$partition" "$CPUS" "$MEM" "$chunk" "$n_runs" "$(date -Is)" "$SAVE_ROOT" >> "${JOB_ROOT}/TRACKING.jsonl"
  fi
}

i=0
for chunk in "${CHUNKS[@]}"; do
  entry="${PARTITIONS[$((i % ${#PARTITIONS[@]}))]}"
  partition="${entry%%:*}"
  qos=""; [[ "$entry" == *:* ]] && qos="${entry#*:}"
  submit_one "$chunk" "$partition" "$qos" "$(printf '%03d' "$i")"
  i=$((i + 1))
done
echo "Done. dry_run=$DRY_RUN slurm_jobs=${#CHUNKS[@]} experiments=$kept  logs: $LOG_DIR"
