#!/bin/bash
# DeepCrack without the RAMA8 F3-F8 tiles in training (configs/exclusion/deepcrack_no_rama_f.yaml),
# seeds 0 1 2, through the normal training array (train + val evaluation per task).
#   bash slurm/submit_no_rama_f.sh                 # extra sbatch options: SBATCH_ARGS=...
set -euo pipefail
cd "$(dirname "$0")/.."
source slurm/env.sh
mkdir -p logs "$RUNS_ROOT/joblists"
export JOBLIST="$RUNS_ROOT/joblists/joblist_no_rama_f_$(date +%Y%m%d_%H%M%S).txt"
CONFIG=configs/exclusion/deepcrack_no_rama_f.yaml
printf "deepcrack %s $CONFIG\n" 0 1 2 > "$JOBLIST"
export TRAIN_ARGS="${TRAIN_ARGS:-}"
JOB_ID=$(sbatch --parsable --partition="$PARTITION" --array=0-2%1 --export=ALL ${SBATCH_ARGS:-} slurm/train_array.sbatch)
echo "Submitted array job ${JOB_ID%%;*} ($JOBLIST)"
