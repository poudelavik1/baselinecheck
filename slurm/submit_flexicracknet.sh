#!/bin/bash
# Train + evaluate FlexiCrackNet (Wan et al. 2025) on the cluster. Login node, from the root of the
# clone whose slurm/env.sh names the dataset (DATA_ROOT) and results folder (RUNS_ROOT):
#
#     bash slurm/submit_flexicracknet.sh                  # test, both recipes x seeds 0 1 2 on 2 GPUs, evaluation
#     ONLY=benchmark bash slurm/submit_flexicracknet.sh   # one recipe only: benchmark | original | both
#     SEEDS="0" bash slurm/submit_flexicracknet.sh        # fewer seeds
#     GPUS=1 bash slurm/submit_flexicracknet.sh           # one run per job instead of two
#     DRY_RUN=1 bash slurm/submit_flexicracknet.sh        # print the job list, submit nothing
#
# Once, on the LOGIN node (compute nodes are offline): fetch the EdgeSAM checkpoint (39 MB) into
#     $WEIGHTS_CACHE/edgesam/edge_sam.pth with   python scripts/download_weights.py --models flexicracknet
#
# 1. GPU test (slurm/test_flexicracknet.sbatch, ~10 min)       -> logs/test_flexicracknet_<id>.out
# 2. ONE training array over every (recipe, seed), starting only if the test passed (afterok).
#    GPUS=n (default 2): each array task trains n runs at once, one per GPU (PACK=n), so the
#    6 runs take 3 jobs and an odd run is paired with a run of the other recipe, never left alone.
#      benchmark protocol (configs/flexicracknet.yaml)           -> same table as the other models
#      original recipe   (configs/original/flexicracknet.yaml)   -> separate "original recipe" table
#    Finished runs are skipped and interrupted ones resume from last.pt: resubmitting is safe.
#    Partitions: $PARTITION from slurm/env.sh (a comma list = whichever node has free GPUs first).
# 3. Evaluation on val + report (slurm/evaluate.sbatch) after the array (afterany).
#    The test set ONCE at the very end:  sbatch --export=ALL,RUN_TEST=1 slurm/evaluate.sbatch
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f slurm/env.sh ] || { echo "Run: cp slurm/env.example.sh slurm/env.sh  and edit it." >&2; exit 1; }
source slurm/env.sh
export PATH="$ENV_DIR/bin:$PATH"
mkdir -p logs "$RUNS_ROOT/joblists"
ONLY="${ONLY:-both}"
GPUS="${GPUS:-2}"
read -r -a SEED_LIST <<< "${SEEDS:-0 1 2}"
PROTOCOLS=()
[ "$ONLY" = "both" ] || [ "$ONLY" = "benchmark" ] && PROTOCOLS+=(benchmark)
[ "$ONLY" = "both" ] || [ "$ONLY" = "original" ] && PROTOCOLS+=(original)
[ "${#PROTOCOLS[@]}" -gt 0 ] || { echo "ONLY must be benchmark, original or both" >&2; exit 1; }
[ -d "$DATA_ROOT" ] || { echo "DATA_ROOT not found: $DATA_ROOT (slurm/env.sh)" >&2; exit 1; }
[ -f "${EDGESAM_CHECKPOINT:-$WEIGHTS_CACHE/edgesam/edge_sam.pth}" ] || {
    echo "EdgeSAM checkpoint missing. Run first:  python scripts/download_weights.py --models flexicracknet" >&2; exit 1; }
echo "data: $DATA_ROOT | runs: $RUNS_ROOT | protocols: ${PROTOCOLS[*]} | seeds: ${SEED_LIST[*]} | GPUs per job: $GPUS"

JOBLIST="$RUNS_ROOT/joblists/joblist_flexicracknet_$(date +%Y%m%d_%H%M%S)_$$.txt"
: > "$JOBLIST"
for P in "${PROTOCOLS[@]}"; do
    PART="$JOBLIST.$P"
    python scripts/make_joblist.py --out "$PART" --runs-root "$RUNS_ROOT" --models flexicracknet \
        --protocol "$P" --seeds "${SEED_LIST[@]}" > /dev/null
    cat "$PART" >> "$JOBLIST"
    rm -f "$PART"
done
COUNT=$(grep -c . "$JOBLIST" || true)
if [ "$COUNT" -eq 0 ]; then
    echo "Nothing to train (all selected runs finished)."
    exit 0
fi
[ "$GPUS" -le "$COUNT" ] || GPUS=$COUNT            # never hold a GPU no run will use
TASKS=$(( (COUNT + GPUS - 1) / GPUS ))
echo "Job list: $JOBLIST ($COUNT runs in $TASKS jobs of $GPUS GPU(s))"
nl -v0 "$JOBLIST"
[ "${DRY_RUN:-0}" = "1" ] && exit 0

TEST=$(sbatch --parsable --partition="$PARTITION" slurm/test_flexicracknet.sbatch)
TEST="${TEST%%;*}"
echo "1. GPU test: job $TEST  (logs/test_flexicracknet_$TEST.out)"

export JOBLIST PACK="$GPUS" TRAIN_ARGS="${TRAIN_ARGS:-}"
ARRAY=$(sbatch --parsable --partition="$PARTITION" --array="0-$((TASKS - 1))%${MAX_PARALLEL:-4}" --export=ALL \
    --gres="gpu:$GPUS" --cpus-per-task=$((8 * GPUS)) --mem=$((24 * GPUS))G --time="${TIME:-3-00:00:00}" \
    --dependency="afterok:$TEST" ${SBATCH_ARGS:-} slurm/train_array.sbatch)
ARRAY="${ARRAY%%;*}"
echo "2. Training: array $ARRAY ($TASKS jobs, starts after test $TEST passes)"

EVAL_ID=$(sbatch --parsable --partition="$PARTITION" --dependency="afterany:$ARRAY" slurm/evaluate.sbatch)
echo "3. Evaluation + report: job ${EVAL_ID%%;*} (after array $ARRAY)"
squeue -u "$USER"
