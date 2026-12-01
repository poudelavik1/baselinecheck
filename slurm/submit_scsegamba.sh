#!/bin/bash
# Resubmit only SCSegamba (SERVER_GUIDE.md section 16): GPU test (20 min), then seeds 0-2 if it passes.
#     bash slurm/submit_scsegamba.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source slurm/env.sh
mkdir -p logs
TEST=$(sbatch --parsable --partition="$PARTITION" --gres=gpu:1 --cpus-per-task=4 --mem=24G --time=00:20:00 \
    --job-name=test_scsegamba --output=logs/test_scsegamba_%j.out \
    --wrap="$SCSEGAMBA_ENV_DIR/bin/python -W ignore scripts/test_scsegamba.py")
echo "SCSegamba GPU test: job $TEST  (logs/test_scsegamba_$TEST.out)"
MIX=$(sbatch --parsable --partition="$PARTITION" --dependency="afterok:$TEST" slurm/scsegamba.sbatch)
echo "SCSegamba seeds 0-2: array ${MIX%%;*} (starts only if job $TEST passes)"
squeue -u "$USER"
