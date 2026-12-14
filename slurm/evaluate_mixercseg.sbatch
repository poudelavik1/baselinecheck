#!/bin/bash
# Re-score MixerCSeg on validation in ITS OWN environment, then rebuild the report.
# Needed after `OVERWRITE=1 evaluate.sbatch`: the main env cannot run MixerCSeg's kernel, so the
# overwrite pass gives it garbage scores (IoU ~0.02 instead of ~0.49).
#   sbatch --dependency=afterany:<overwrite eval job> slurm/evaluate_mixercseg.sbatch
#SBATCH --job-name=crackbench_eval_mixercseg
#SBATCH --partition=ASL-gpu          # <PARTITION>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.out

set -uo pipefail
source slurm/common.sh "$MIXERCSEG_ENV_DIR"
COMMON=(--data-root "$DATA_ROOT" --runs-root "$RUNS_ROOT")
STATUS=0

python -u evaluate.py --split val --models mixercseg --overwrite "${COMMON[@]}" || STATUS=1

# The report needs the main env (pandas, matplotlib).
"$ENV_DIR/bin/python" -u make_report.py --qualitative "${COMMON[@]}" || STATUS=1

echo "===== finished $(date) | exit $STATUS ====="
exit $STATUS
