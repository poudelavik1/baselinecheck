#!/bin/bash
# DeepCrack without the RAMA8 F3-F8 tiles in training (configs/exclusion/deepcrack_no_rama_f.yaml),
# seeds 0 1 2, through the normal training array; each task also scores its run on val (EVAL_AFTER=1).
# Afterwards one short job evaluates the benchmark DeepCrack runs on val if needed and writes the
# comparison (scripts/compare_no_rama_f.py) to $RUNS_ROOT/no_rama_f/comparison/.
#   bash slurm/submit_no_rama_f.sh                 # extra sbatch options: SBATCH_ARGS=...
set -euo pipefail
cd "$(dirname "$0")/.."
source slurm/env.sh
mkdir -p logs "$RUNS_ROOT/joblists"
export JOBLIST="$RUNS_ROOT/joblists/joblist_no_rama_f_$(date +%Y%m%d_%H%M%S).txt"
CONFIG=configs/exclusion/deepcrack_no_rama_f.yaml
printf "deepcrack %s $CONFIG\n" 0 1 2 > "$JOBLIST"
export TRAIN_ARGS="${TRAIN_ARGS:-}" EVAL_AFTER=1
JOB_ID=$(sbatch --parsable --partition="$PARTITION" --array=0-2%1 --export=ALL ${SBATCH_ARGS:-} slurm/train_array.sbatch)
JOB_ID="${JOB_ID%%;*}"
echo "Submitted array job $JOB_ID ($JOBLIST)"
CMP_ID=$(sbatch --parsable --partition="$PARTITION" --dependency="afterany:$JOB_ID" --job-name=crackbench_compare \
    --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=03:00:00 --output=logs/%x_%j.out --wrap \
    "source slurm/env.sh && export PATH=\$ENV_DIR/bin:\$PATH && \
     python -u evaluate.py --split val --models deepcrack --seeds 0 1 2 --data-root \$DATA_ROOT --runs-root \$RUNS_ROOT --no-efficiency && \
     python -u scripts/compare_no_rama_f.py --runs-root \$RUNS_ROOT")
echo "Queued comparison job ${CMP_ID%%;*} (after $JOB_ID): results in $RUNS_ROOT/no_rama_f/comparison/"
