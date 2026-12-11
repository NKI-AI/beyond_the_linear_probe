#!/bin/bash
# Pack the segmentation configs into multi-run SLURM jobs (a wrapper around ../classification/submit_batched.sh,
# which documents every option).
#
#   bash submit_batched.sh [--dry-run] [--datasets amos22,kits23] [--only REGEX] ...
#
# Runs live under <FM_SAVE_ROOT>/seg; the job files under <FM_SAVE_ROOT>/seg/batched.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
exec bash "$HERE/../classification/submit_batched.sh" \
  --root "$HERE" \
  --env "${FM_SEG_ENV:-$HERE/../paths.env}" \
  --save-subdir seg \
  --datasets amos22,kits23,lits,msd_pancreas,totalseg \
  --all-methods "lin dec lora fullft lora_lin fullft_lin" \
  --backbones "tapct spectre jolia" \
  --modes "joint joint_lm pertask pertask_cm joint_s43 joint_s44" \
  --job-prefix seg \
  "$@"
