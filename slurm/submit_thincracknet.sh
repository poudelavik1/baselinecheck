#!/bin/bash
# Train + evaluate ThinCrackNet (own model) on the cluster. Login node, repo root:
#
#     bash slurm/submit_thincracknet.sh                  # test, then both recipes x seeds 0 1 2, then evaluation
#     ONLY=benchmark bash slurm/submit_thincracknet.sh   # one recipe only (benchmark | original)
#     SEEDS="0" bash slurm/submit_thincracknet.sh        # fewer seeds
#     DRY_RUN=1 bash slurm/submit_thincracknet.sh        # print the job lists, submit nothing
#
# 1. GPU test (slurm/test_thincracknet.sbatch, ~5 min)        -> logs/test_thincracknet_<id>.out
# 2. Training arrays, start only if the test passed (afterok):
#      benchmark protocol (configs/thincracknet.yaml)           -> same table as the other 20 models
#      original recipe   (configs/original/thincracknet.yaml)   -> separate "original recipe" table
#    Finished runs are skipped and interrupted ones resume from last.pt: resubmitting is safe.
# 3. Evaluation on val + report (slurm/evaluate.sbatch) after both arrays (afterany).
#    The test set ONCE at the very end:  sbatch --export=ALL,RUN_TEST=1 slurm/evaluate.sbatch
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f slurm/env.sh ] || { echo "Run: cp slurm/env.example.sh slurm/env.sh  and edit it." >&2; exit 1; }
source slurm/env.sh
export PATH="$ENV_DIR/bin:$PATH"
mkdir -p logs
ONLY="${ONLY:-both}"
read -r -a SEED_LIST <<< "${SEEDS:-0 1 2}"
PROTOCOLS=()
[ "$ONLY" = "both" ] || [ "$ONLY" = "benchmark" ] && PROTOCOLS+=(benchmark)
[ "$ONLY" = "both" ] || [ "$ONLY" = "original" ] && PROTOCOLS+=(original)
[ "${#PROTOCOLS[@]}" -gt 0 ] || { echo "ONLY must be benchmark, original or both" >&2; exit 1; }
echo "data: $DATA_ROOT | runs: $RUNS_ROOT | protocols: ${PROTOCOLS[*]} | seeds: ${SEED_LIST[*]}"

if [ "${DRY_RUN:-0}" = "1" ]; then
    for P in "${PROTOCOLS[@]}"; do
        DRY_RUN=1 bash slurm/submit.sh --models thincracknet --protocol "$P" --seeds "${SEED_LIST[@]}"
    done
    exit 0
fi

TEST=$(sbatch --parsable --partition="$PARTITION" slurm/test_thincracknet.sbatch)
TEST="${TEST%%;*}"
echo "1. GPU test: job $TEST  (logs/test_thincracknet_$TEST.out)"

ARRAYS=()
for P in "${PROTOCOLS[@]}"; do
    OUT=$(SBATCH_ARGS="--dependency=afterok:$TEST ${SBATCH_ARGS:-}" EVAL=0 \
          bash slurm/submit.sh --models thincracknet --protocol "$P" --seeds "${SEED_LIST[@]}")
    echo "$OUT"
    ID=$(echo "$OUT" | grep -o 'Submitted array job [0-9]*' | grep -o '[0-9]*$' || true)
    if [ -n "$ID" ]; then
        ARRAYS+=("$ID")
        echo "2. $P recipe: array $ID (starts after test $TEST passes)"
    fi
done

if [ "${#ARRAYS[@]}" -gt 0 ]; then
    DEP=$(IFS=:; echo "${ARRAYS[*]}")
    EVAL_ID=$(sbatch --parsable --partition="$PARTITION" --dependency="afterany:$DEP" slurm/evaluate.sbatch)
    echo "3. Evaluation + report: job ${EVAL_ID%%;*} (after arrays $DEP)"
else
    echo "Nothing new to train (all selected runs finished)."
fi
squeue -u "$USER"
