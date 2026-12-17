#!/bin/bash
# FlexiCrackNet GPU test (about 5-10 min): loads the EdgeSAM checkpoint (strict), checks that the
# encoder is frozen, runs forward/backward under AMP at 256 and 512, then 1 smoke epoch of both
# recipes (benchmark + original). Writes to $RUNS_ROOT/_smoke_flexicracknet, never to the real
# runs folder. Submitted by slurm/submit_flexicracknet.sh, or alone:
#     sbatch slurm/test_flexicracknet.sbatch
#SBATCH --job-name=test_flexicracknet
#SBATCH --partition=ASL-gpu          # <PARTITION>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.out

set -euo pipefail
source slurm/common.sh
SMOKE_ROOT="$RUNS_ROOT/_smoke_flexicracknet"

python - <<'PY'
import torch
from models import build_model
m = build_model("flexicracknet", pretrained=True, config={}).cuda().train()
net = m.net
assert not net.sam.training, "EdgeSAM encoder must stay in eval mode"
frozen = sum(p.numel() for p in net.sam.parameters())
trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
assert all(not p.requires_grad for p in net.sam.parameters())
print(f"EdgeSAM loaded (strict) and frozen: {frozen / 1e6:.2f} M | trainable {trainable / 1e6:.2f} M")
for batch, size in ((16, 256), (2, 512)):
    x = torch.rand(batch, 3, size, size, device="cuda")
    with torch.autocast("cuda"):
        out = m(x)
    assert out.shape == (batch, 1, size, size), out.shape
    assert torch.isfinite(out).all(), "non-finite logits under AMP: set train.amp=false (TRAIN_ARGS)"
    out.float().mean().backward()
    assert all(p.grad is None for p in net.sam.parameters()), "gradient reached the frozen encoder"
    print(f"batch {batch} x {size}: logits {tuple(out.shape)}, "
          f"peak GPU memory (AMP) {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
    m.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
PY

for CONFIG in configs/flexicracknet.yaml configs/original/flexicracknet.yaml; do
    echo "----- smoke epoch: $CONFIG"
    LOG=$(python -u train.py --config "$CONFIG" --seed 0 --smoke-test --force \
        --data-root "$DATA_ROOT" --runs-root "$SMOKE_ROOT" 2>&1)
    echo "$LOG"
    # train.py skips NaN steps and still exits 0: fail the test here so the arrays never start.
    if echo "$LOG" | grep -q "non-finite loss"; then
        echo "FAILED: non-finite loss with $CONFIG. Retry with mixed precision off:" >&2
        echo "  TRAIN_ARGS=\"--set train.amp=false\" bash slurm/submit_flexicracknet.sh" >&2
        exit 1
    fi
done
echo "===== FlexiCrackNet test passed $(date) ====="
