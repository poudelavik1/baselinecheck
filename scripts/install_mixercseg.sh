#!/bin/bash
# Environment for MixerCSeg (VMamba's selective-scan kernel must be compiled for the GPU).
# 1) LOGIN node (needs internet), from the repo root:
#        bash scripts/install_mixercseg.sh
#    Creates the env (official README: python 3.10, torch 2.1.0 + cu118) and clones the code.
#    If an env named mixercseg already exists (e.g. from ~/MixerCSeg), it is reused and only the
#    packages the benchmark needs are added.
# 2) GPU node, to compile the kernel (needs nvcc; the login node has no GPU):
#        srun -p ASL-gpu --gres=gpu:1 --cpus-per-task=8 --mem=24G --time=01:00:00 \
#             bash scripts/install_mixercseg.sh kernel
# 3) Check, then train:
#        srun -p ASL-gpu --gres=gpu:1 --cpus-per-task=4 --mem=24G --time=00:20:00 \
#             $HOME/.conda/envs/mixercseg/bin/python scripts/test_mixercseg.py       # must end with PASS
#        sbatch slurm/mixercseg.sbatch
# If the kernel does not build, skip MixerCSeg: nothing else depends on it.
set -euo pipefail
cd "$(dirname "$0")/.."
ENV_DIR="${MIXERCSEG_ENV_DIR:-$HOME/.conda/envs/mixercseg}"

if [ "${1:-}" = "kernel" ]; then
    export PATH="$ENV_DIR/bin:$PATH"
    command -v nvcc >/dev/null || { [ -d /usr/local/cuda/bin ] && export PATH="/usr/local/cuda/bin:$PATH"; }
    command -v nvcc >/dev/null || { echo "nvcc not found: load a CUDA module (module avail cuda) or install cuda-nvcc into the env"; exit 1; }
    echo "nvcc: $(nvcc --version | tail -n 1)"
    (cd third_party/MixerCSeg/VMamba/models/kernels/selective_scan && python setup.py install)
    python -c "import torch, selective_scan_cuda_oflex; print('selective_scan_cuda_oflex ok, torch', torch.__version__)"
    exit 0
fi

command -v conda >/dev/null || source /opt/miniconda3/etc/profile.d/conda.sh
if [ ! -x "$ENV_DIR/bin/python" ]; then
    conda create -y -p "$ENV_DIR" python=3.10
    "$ENV_DIR/bin/pip" install torch==2.1.0+cu118 torchvision==0.16.0+cu118 \
        -f https://download.pytorch.org/whl/torch_stable.html
fi
PIP="$ENV_DIR/bin/python -m pip"
# The model's own imports (mmcv / mmseg / fvcore are stubbed when missing: they are not used for training)
$PIP install "timm==0.4.12" einops triton packaging
# What the benchmark code itself needs in this env (train.py, data.py, evaluate.py):
$PIP install "albumentations>=1.4,<2.1" opencv-python-headless pyyaml scipy scikit-image pandas matplotlib thop "numpy<2"

bash scripts/install_third_party.sh mixercseg
"$ENV_DIR/bin/python" -c "import torch; print('torch', torch.__version__, '| cuda build', torch.version.cuda)"
echo "Environment: $ENV_DIR  -> set MIXERCSEG_ENV_DIR in slurm/env.sh if it differs"
echo "Next: compile the kernel on a GPU node (step 2 at the top of this file)."
