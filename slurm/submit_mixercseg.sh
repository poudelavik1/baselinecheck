#!/bin/bash
# Resubmit only MixerCSeg (SERVER_GUIDE.md section 16): GPU test (20 min), then seeds 0-2 if it passes.
#     bash slurm/submit_mixercseg.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source slurm/env.sh
mkdir -p logs
TEST=$(sbatch --parsable --partition="$PARTITION" --gres=gpu:1 --cpus-per-task=4 --mem=24G --time=00:20:00 \
    --job-name=test_mixercseg --output=logs/test_mixercseg_%j.out \
    --wrap="$MIXERCSEG_ENV_DIR/bin/python -W ignore scripts/test_mixercseg.py")
echo "MixerCSeg GPU test: job $TEST  (logs/test_mixercseg_$TEST.out)"
MIX=$(sbatch --parsable --partition="$PARTITION" --dependency="afterok:$TEST" slurm/mixercseg.sbatch)
echo "MixerCSeg seeds 0-2: array ${MIX%%;*} (starts only if job $TEST passes)"
squeue -u "$USER"
