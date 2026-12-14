#!/bin/bash
# ThinCrackNet GPU test (about 5 min): builds the model, runs 1 smoke epoch of BOTH recipes
# (benchmark + original) and prints GPU memory. Writes to $RUNS_ROOT/_smoke_thincracknet,
# never to the real runs folder. Submitted by slurm/submit_thincracknet.sh, or alone:
#     sbatch slurm/test_thincracknet.sbatch
#SBATCH --job-name=test_thincracknet
#SBATCH --partition=ASL-gpu          # <PARTITION>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.out

set -euo pipefail
source slurm/common.sh
SMOKE_ROOT="$RUNS_ROOT/_smoke_thincracknet"

python - <<'PY'
import torch
from models import build_model
for ds in (False, True):
    m = build_model("thincracknet", pretrained=False, config={"recipe": {"deep_supervision": ds}}).cuda().train()
    x = torch.rand(16, 3, 256, 256, device="cuda")
    with torch.autocast("cuda"):
        out = m(x)
    main = out[0] if isinstance(out, tuple) else out
    assert torch.isfinite(main).all(), "non-finite logits under AMP: set train.amp=false (TRAIN_ARGS)"
    main.float().mean().backward()
    n_aux = len(out[1]) if isinstance(out, tuple) else 0
    print(f"deep_supervision={ds}: logits {tuple(main.shape)}, aux outputs {n_aux}, "
          f"params {sum(p.numel() for p in m.parameters()) / 1e6:.2f} M, "
          f"peak GPU memory (batch 16, AMP) {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
    torch.cuda.reset_peak_memory_stats()
PY

for CONFIG in configs/thincracknet.yaml configs/original/thincracknet.yaml; do
    echo "----- smoke epoch: $CONFIG"
    LOG=$(python -u train.py --config "$CONFIG" --seed 0 --smoke-test --force \
        --data-root "$DATA_ROOT" --runs-root "$SMOKE_ROOT" 2>&1)
    echo "$LOG"
    # train.py skips NaN steps and still exits 0: fail the test here so the arrays never start.
    if echo "$LOG" | grep -q "non-finite loss"; then
        echo "FAILED: non-finite loss with $CONFIG. Retry with mixed precision off:" >&2
        echo "  TRAIN_ARGS=\"--set train.amp=false\" bash slurm/submit_thincracknet.sh" >&2
        exit 1
    fi
done
echo "===== ThinCrackNet test passed $(date) ====="
