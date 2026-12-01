"""MixerCSeg (Zhao et al., CVPR 2026, arXiv 2603.01361), from the official code.

https://github.com/spiderforest/MixerCSeg (MIT). The encoder uses VMamba's selective-scan
CUDA kernel, compiled into its own conda environment: scripts/install_mixercseg.sh
creates the env and clones the code into third_party/MixerCSeg, and
scripts/test_mixercseg.py checks it on a GPU node.

The network is built exactly as the official build_MixerCSeg (embed dims 16-32-64-128,
depths 1-1-1-1, state dims 8-8-16-16, SRF decoder) and is trained from scratch, as in the
paper. Three things the benchmark needs around it, none of which changes the weights:

* Input size. The DEGConv of the last stage needs >= 8x8 px per spatial block, so the
  official code only runs on 512x512 inputs (it resizes every image to 512). Here a tile is
  reflect-padded to a multiple of 256 and upsampled 2x (a 256 crop becomes 512, as in the
  official recipe for 256 px datasets); the logits are averaged back to the tile size.
* The SRF decoder upsamples to a size fixed at build time; it is set to the input size on
  every forward pass, so the sliding-window evaluation can use other sizes.
* SyncBatchNorm (the official encoder converts to it) is turned back into BatchNorm2d: one
  GPU, no process group; on a single GPU both compute the same thing.
Also, the DEGConv orientation histogram is computed without its Python loop (same numbers,
much faster), and the mixer's outputs are cast back to the scan's float32 so that mixed
precision (AMP) works (the official code trains in float32 only).
"""

from __future__ import annotations

import argparse
import logging
import sys
import types

import torch
import torch.nn.functional as F
from torch import nn

from .third_party import foreign_packages, third_party_dir

PACKAGES = ("models", "VMamba", "util", "datasets", "eval", "engine")
SCALE = 2          # 256 px crops -> the 512 px the official encoder needs
MULTIPLE = 256     # input (before upsampling) is padded to this; x SCALE = multiple of 512


class MixerCSeg(nn.Module):
    """Expects input normalized with mean 0.5 / std 0.5, as in the official loader."""

    def __init__(self, network: nn.Module):
        super().__init__()
        self.network = network

    def forward(self, x):
        height, width = x.shape[-2:]
        pad_h, pad_w = (-height) % MULTIPLE, (-width) % MULTIPLE
        if pad_h or pad_w:
            mode = "reflect" if pad_h < height and pad_w < width else "replicate"
            x = F.pad(x, (0, pad_w, 0, pad_h), mode=mode)
        x = F.interpolate(x, scale_factor=SCALE, mode="bilinear", align_corners=False)
        self.network.decoder.size = tuple(x.shape[-2:])
        logits = self.network(x)
        logits = F.avg_pool2d(logits, SCALE)
        return logits[..., :height, :width]


def _stub_missing_packages() -> None:
    """mmseg / mmcv / fvcore are imported by the official code but not used for training."""
    def missing(name: str) -> bool:
        try:
            __import__(name)
            return False
        except Exception:
            return True

    if missing("mmseg.utils"):
        mmseg, utils = types.ModuleType("mmseg"), types.ModuleType("mmseg.utils")
        utils.get_root_logger = lambda *a, **k: logging.getLogger("mmseg")
        mmseg.utils = utils
        sys.modules.update({"mmseg": mmseg, "mmseg.utils": utils})
    if missing("mmcv.runner"):
        mmcv, runner = types.ModuleType("mmcv"), types.ModuleType("mmcv.runner")
        runner._load_checkpoint = lambda path, **k: torch.load(path, map_location="cpu")
        mmcv.runner = runner
        sys.modules.update({"mmcv": mmcv, "mmcv.runner": runner})
    if missing("fvcore.nn"):
        fvcore, nn_ = types.ModuleType("fvcore"), types.ModuleType("fvcore.nn")
        for name in ("FlopCountAnalysis", "flop_count_str", "flop_count", "parameter_count"):
            setattr(nn_, name, None)
        fvcore.nn = nn_
        sys.modules.update({"fvcore": fvcore, "fvcore.nn": nn_})
    if missing("triton") and not torch.cuda.is_available():
        # CPU-only machines (tests): VMamba's Triton modules use @triton.jit at import time. A permissive
        # stub only while they are imported; MixerCSeg uses the PyTorch path for CPU tensors anyway.
        import timm.models.layers  # noqa: F401

        class Anything:
            def __init__(self, *args, **kwargs):
                pass

            def __call__(self, *args, **kwargs):
                return args[0] if len(args) == 1 and callable(args[0]) and not kwargs else Anything()

            def __getattr__(self, name):
                if name.startswith("__"):
                    raise AttributeError(name)
                return Anything()

        def module_getattr(name: str):
            if name.startswith("__"):
                raise AttributeError(name)
            return Anything()
        triton, language = types.ModuleType("triton"), types.ModuleType("triton.language")
        triton.__version__ = "0.0.0"
        triton.__getattr__ = language.__getattr__ = module_getattr
        triton.language = language
        sys.modules.update({"triton": triton, "triton.language": language})
        try:
            import VMamba.models.csm_triton  # noqa: F401
        finally:
            del sys.modules["triton"], sys.modules["triton.language"]


def _fast_hog_feature(self, x: torch.Tensor) -> torch.Tensor:
    """HoGEdgeGateConv.get_hog_feature without the per-cell bincount loop (same tensor)."""
    x_mean = x.mean(dim=1, keepdim=True)
    b, _, h, w = x_mean.shape
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=x.device).view(1, 1, 3, 3)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32, device=x.device).view(1, 1, 3, 3)
    dx = F.conv2d(x_mean.float(), sobel_x, padding=1)
    dy = F.conv2d(x_mean.float(), sobel_y, padding=1)
    direction = torch.abs(torch.atan2(dy, dx))
    cell_h, cell_w = self.cell_size
    h_cells, w_cells = int(h / cell_h), int(w / cell_w)
    dirs = direction[:, :, :h_cells * cell_h, :w_cells * cell_w].reshape(b, h_cells, w_cells, -1)
    bins = torch.clamp((dirs / (torch.pi / self.nbins)).floor().long(), 0, self.nbins - 1)
    counts = F.one_hot(bins, self.nbins).sum(dim=-2) / 64
    start = torch.pi / (2 * self.nbins)
    centres = torch.linspace(start, torch.pi - start, self.nbins, device=x.device)
    return (centres * counts).permute(0, 3, 1, 2).to(x.dtype)


def _revert_sync_bn(module: nn.Module) -> nn.Module:
    if isinstance(module, nn.SyncBatchNorm):
        plain = nn.BatchNorm2d(module.num_features, module.eps, module.momentum, module.affine,
                               module.track_running_stats)
        if module.affine:
            plain.weight, plain.bias = module.weight, module.bias
        plain.running_mean, plain.running_var = module.running_mean, module.running_var
        plain.num_batches_tracked = module.num_batches_tracked
        return plain
    for name, child in module.named_children():
        setattr(module, name, _revert_sync_bn(child))
    return module


def _keep_scan_dtype(network: nn.Module) -> nn.Module:
    """Mixed precision: the mixer writes its global / local module outputs back into the selective-scan
    output by index (ys[...] = g_ys). The scan output is float32, but under autocast the modules return
    float16 and the index_put fails. Cast each output to its input's dtype (forward patched per instance,
    so the state_dict keys stay the official ones). In float32 this changes nothing."""
    def keep(module: nn.Module) -> None:
        inner = module.forward

        def forward(x, *args, **kwargs):
            return inner(x, *args, **kwargs).to(x.dtype)
        module.forward = forward

    for module in network.modules():
        if getattr(module, "mixer", False):
            for name in ("global_module", "local_module"):
                if isinstance(getattr(module, name, None), nn.Module):
                    keep(getattr(module, name))
    return network


def build_mixercseg() -> nn.Module:
    repository = third_party_dir("MixerCSeg", "MIXERCSEG_DIR")
    with foreign_packages(repository, PACKAGES):
        _stub_missing_packages()
        from models import build_MixerCSeg  # type: ignore[import-not-found]
        from models.layers.hog_edge import HoGEdgeGateConv  # type: ignore[import-not-found]

        HoGEdgeGateConv.get_hog_feature = _fast_hog_feature
        args = argparse.Namespace(device="cpu", load_width=512, load_height=512, BCELoss_ratio=1.0,
                                  DiceLoss_ratio=1.0)
        network, _ = build_MixerCSeg(args)   # the official criterion is not used (benchmark loss)
        if not torch.cuda.is_available():    # CPU tests: the Triton cross-scan needs a GPU
            import VMamba.models.csm_triton as csm  # type: ignore[import-not-found]
            import VMamba.models.vmamba as vmamba  # type: ignore[import-not-found]

            vmamba.cross_scan_fn = lambda x, in_channel_first=True, out_channel_first=True, one_by_one=False, \
                scans=0, force_torch=False: csm.CrossScanF.apply(x, in_channel_first, out_channel_first, one_by_one,
                                                                 scans)
            vmamba.cross_merge_fn = lambda y, in_channel_first=True, out_channel_first=True, one_by_one=False, \
                scans=0, force_torch=False: csm.CrossMergeF.apply(y, in_channel_first, out_channel_first, one_by_one,
                                                                  scans)
    return MixerCSeg(_keep_scan_dtype(_revert_sync_bn(network)))
