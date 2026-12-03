"""SCSegamba (Liu et al., CVPR 2025), from the official code.

https://github.com/Karl1109/SCSegamba (Apache-2.0). The repository needs mamba-ssm
(compiled CUDA kernels) and mmcv-full, so it lives in its own conda environment:
scripts/install_scsegamba.sh creates the env and clones the code into
third_party/SCSegamba, and scripts/test_scsegamba.py checks it in an srun session.

The network is built exactly as the official models/decoder.py does (SAVSS backbone,
arch='Crack', + MFS head) and is trained from scratch, as in the paper.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .mixercseg import _revert_sync_bn
from .third_party import foreign_packages, third_party_dir


class SCSegamba(nn.Module):
    """Expects input normalized with mean 0.5 / std 0.5, as in the official loader."""

    def __init__(self, network: nn.Module, multiple: int = 32):
        super().__init__()
        self.network = network
        self.multiple = multiple

    def forward(self, x):
        # The official SAVSS layer recovers the token grid as H = W = sqrt(L): it only takes square inputs.
        # Pad to a square side that is a multiple of 32 (training crops are 256x256: unchanged).
        height, width = x.shape[-2:]
        side = -(-max(height, width) // self.multiple) * self.multiple
        pad_h, pad_w = side - height, side - width
        if pad_h or pad_w:
            mode = "reflect" if pad_h < height and pad_w < width else "replicate"
            x = F.pad(x, (0, pad_w, 0, pad_h), mode=mode)
        logits = self.network(x)
        if logits.shape[-2:] != x.shape[-2:]:
            logits = F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return logits[..., :height, :width]


def _dysample_sample(self, x, offset):
    """Official DySample.sample with one .view -> .reshape: for batch > 1 the coordinate tensor is not
    contiguous (meshgrid + transpose broadcast against the offsets) and .view raises. Same numbers."""
    B, _, H, W = offset.shape
    offset = offset.view(B, 2, -1, H, W)
    coords_h = torch.arange(H) + 0.5
    coords_w = torch.arange(W) + 0.5
    coords = torch.stack(torch.meshgrid([coords_w, coords_h], indexing="ij")
                         ).transpose(1, 2).unsqueeze(1).unsqueeze(0).type(x.dtype).to(x.device)
    normalizer = torch.tensor([W, H], dtype=x.dtype, device=x.device).view(1, 2, 1, 1, 1)
    coords = 2 * (coords + offset) / normalizer - 1
    coords = F.pixel_shuffle(coords.reshape(B, -1, H, W), self.scale).view(
        B, 2, -1, self.scale * H, self.scale * W).permute(0, 2, 3, 4, 1).contiguous().flatten(0, 1)
    return F.grid_sample(x.reshape(B * self.groups, -1, H, W), coords, mode="bilinear",
                         align_corners=False, padding_mode="border").view(B, -1, self.scale * H, self.scale * W)


# The official classes, imported once per process. foreign_packages releases the module names after the
# build, so a second build (evaluate.py: evaluation, then efficiency) would import mmcls again, and mmcls
# registers its 'mmcls' scope in mmcv's global registry at import: the second registration fails
# ("AssertionError: scope mmcls exists in model registry"). Reusing the classes avoids the re-import.
_CLASSES: tuple | None = None


def build_scsegamba() -> nn.Module:
    global _CLASSES
    repository = third_party_dir("SCSegamba", "SCSEGAMBA_DIR")
    with foreign_packages(repository, ("models", "mmcls", "util", "datasets", "eval")):
        if _CLASSES is None:
            # Import order matters: models/__init__ -> decoder -> SAVSS -> SAVSS_layer -> models.GBC is the
            # official order; importing SAVSS first makes SAVSS_layer re-enter the half-loaded SAVSS module.
            from models.decoder import Decoder  # type: ignore[import-not-found]
            from mmcls.SAVSS_dev.models.SAVSS.SAVSS import SAVSS  # type: ignore[import-not-found]
            from models.DySample import DySample  # type: ignore[import-not-found]

            DySample.sample = _dysample_sample
            _CLASSES = (Decoder, SAVSS)
        Decoder, SAVSS = _CLASSES
        backbone = SAVSS(arch="Crack", out_indices=(0, 1, 2, 3), drop_path_rate=0.2, final_norm=True,
                         convert_syncbn=True)
        network = Decoder(backbone)
    # One GPU, no process group: SyncBatchNorm (convert_syncbn) back to BatchNorm2d, same computation.
    return SCSegamba(_revert_sync_bn(network))
