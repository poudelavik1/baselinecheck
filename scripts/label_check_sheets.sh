#!/bin/bash
# Label-check sheets of the own drone tiles with the lowest IoU (RAMA8 F3-F8, EH104), for the benchmark
# DeepCrack (seed 0): val tiles (never trained on) and train tiles (trained on, yet not learned?).
#   bash scripts/label_check_sheets.sh           # CPU, a few minutes; output in $RUNS_ROOT/label_check/
set -euo pipefail
cd "$(dirname "$0")/.."
source slurm/env.sh
export PATH="$ENV_DIR/bin:$PATH"
RUN="$RUNS_ROOT/benchmark/deepcrack/seed_0"
OUT="$RUNS_ROOT/label_check"
for split in val train; do
    python -u scripts/label_check_benchmark.py --run "$RUN" --split $split --pattern '^f[3-8]_r' \
        --title "RAMA8 F3-F8" --out "$OUT/rama_f3_f8"
    python -u scripts/label_check_benchmark.py --run "$RUN" --split $split --pattern '^eh104_' \
        --title "EH104" --out "$OUT/eh104"
done
ls -la "$OUT"
