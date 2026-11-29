#!/bin/bash
# Submit the whole baseline benchmark on dataset v3 (SERVER_GUIDE.md section 16). Login node, repo root:
#     bash slurm/submit_v3.sh
# 1. MixerCSeg GPU test (20 min): kernel, batch size, time per step  -> logs/test_mixercseg_<id>.out
# 2. Every main-env model (core, tier1, tier2 = CrackFormer-II) x seeds 0 1 2, then evaluation + report
# 3. MixerCSeg x seeds 0 1 2 (own env), only if its test passed; each task evaluates its run on val
# Afterwards, when everything is done: sbatch slurm/evaluate.sbatch (report with MixerCSeg included), and ONCE at
# the very end: sbatch --export=ALL,RUN_TEST=1 slurm/evaluate.sbatch + RUN_TEST=1 for slurm/mixercseg.sbatch.
set -euo pipefail
cd "$(dirname "$0")/.."
source slurm/env.sh
mkdir -p logs
echo "data: $DATA_ROOT | runs: $RUNS_ROOT"

TEST=$(sbatch --parsable --partition="$PARTITION" --gres=gpu:1 --cpus-per-task=4 --mem=24G --time=00:20:00 \
    --job-name=test_mixercseg --output=logs/test_mixercseg_%j.out \
    --wrap="$MIXERCSEG_ENV_DIR/bin/python -W ignore scripts/test_mixercseg.py")
echo "1. MixerCSeg GPU test: job $TEST  (logs/test_mixercseg_$TEST.out)"

echo "2. Main-env models:"
EVAL=1 bash slurm/submit.sh --tiers core tier1 tier2

MIX=$(sbatch --parsable --partition="$PARTITION" --dependency="afterok:$TEST" slurm/mixercseg.sbatch)
echo "3. MixerCSeg seeds 0-2: array ${MIX%%;*} (starts only if job $TEST passes)"
squeue -u "$USER"
