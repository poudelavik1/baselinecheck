"""DeepCrack+ : DeepCrack (Liu et al., 2019) with four changes, each switchable for an ablation.

The original DeepCrack (models/deepcrack.py) stays unchanged: it is the benchmark baseline.

1. Backbone: VGG-16-BN is replaced by an ImageNet-pretrained ResNet-34 / ResNet-50 / ConvNeXt-T
   (segmentation_models_pytorch encoders, the same weights the benchmark's U-Nets load, so the
   offline weight cache already holds them). These backbones start at 1/2 (ResNet) or 1/4
   (ConvNeXt) resolution, while VGG's first stage works at full resolution, which matters for
   1-2 px cracks. A light full-resolution stem (two 3x3 convs on the image) therefore gives an
   extra side output at 1/1 (full_res_stem=True).
2. Side attention: an scSE block (concurrent spatial and channel squeeze-and-excitation,
   Roy et al. 2018) reweights each stage's features before its 1x1 side convolution.
3. Attention-guided fusion: instead of one fixed 1x1 convolution over the side maps, a small
   head looks at all scales (16 channels per stage, upsampled to full size) and predicts one
   weight map per side output; a softmax over the sides makes the weights sum to 1 at every
   pixel, so the fusion can trust fine scales on thin cracks and coarse scales elsewhere.
4. Guided filter: the fused logits are refined by a differentiable guided filter (He et al.
   2013; trainable form of Wu et al. 2018) whose guidance image is learned from the full-resolution
   features. DeepCrack used guided filtering as post-processing (+~0.8 F-score); here it is part
   of the network, so it is trained end to end and the benchmark still scores the raw output.

Output contract as DeepCrack: logits (N, 1, H, W); in train mode (logits, [side logits]) for
deep supervision (loss.aux_weight > 0).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .blocks import SCSE, ConvBNReLU

BACKBONES = {"resnet34": "resnet34", "resnet50": "resnet50", "convnext_t": "tu-convnext_tiny"}


def box_filter(x: torch.Tensor, r: int) -> torch.Tensor:
    """Mean over a (2r+1) x (2r+1) window, borders handled by counting only the pixels inside."""
    k = 2 * r + 1
    ones = torch.ones(1, 1, x.shape[-2], x.shape[-1], device=x.device, dtype=x.dtype)
    total = F.avg_pool2d(F.pad(x, (r, r, r, r)), k, stride=1)
    count = F.avg_pool2d(F.pad(ones, (r, r, r, r)), k, stride=1)
    return total / count


class GuidedFilter(nn.Module):
    """y = mean(a) * I + mean(b), with a, b the local linear fit of p on the guidance I."""

    def __init__(self, radius: int = 4, eps: float = 1e-2):
        super().__init__()
        self.radius = radius
        self.log_eps = nn.Parameter(torch.tensor(float(eps)).log())   # learned regularization

    def forward(self, guide: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        r, eps = self.radius, self.log_eps.exp()
        guide, p = guide.float(), p.float()          # the variance terms need fp32 under AMP
        mean_i, mean_p = box_filter(guide, r), box_filter(p, r)
        cov_ip = box_filter(guide * p, r) - mean_i * mean_p
        var_i = box_filter(guide * guide, r) - mean_i * mean_i
        a = cov_ip / (var_i + eps)
        b = mean_p - a * mean_i
        return box_filter(a, r) * guide + box_filter(b, r)


class AttentionFusion(nn.Module):
    """Per-pixel softmax weights over the side outputs, predicted from all scales together."""

    def __init__(self, channels: list[int], width: int = 16):
        super().__init__()
        self.reduce = nn.ModuleList(nn.Conv2d(c, width, 1) for c in channels)
        self.head = nn.Sequential(
            ConvBNReLU(width * len(channels), 64), nn.Conv2d(64, len(channels), 1))
        nn.init.zeros_(self.head[-1].weight)          # start as the plain average of the sides
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, features: list[torch.Tensor], sides: list[torch.Tensor]) -> torch.Tensor:
        size = sides[0].shape[-2:]
        context = torch.cat([F.interpolate(reduce(f), size=size, mode="bilinear", align_corners=False)
                             for reduce, f in zip(self.reduce, features)], 1)
        weights = torch.softmax(self.head(context), 1)
        return (weights * torch.cat(sides, 1)).sum(1, keepdim=True)


class DeepCrackPlus(nn.Module):
    """Expects ImageNet-normalized input; returns logits, or (logits, side logits) in train mode."""

    def __init__(self, backbone: str = "resnet34", pretrained: bool = True, full_res_stem: bool = True,
                 side_attention: bool = True, fusion: str = "attention", guided_filter: bool = True,
                 gf_radius: int = 4, gf_eps: float = 1e-2):
        super().__init__()
        import segmentation_models_pytorch as smp

        if backbone not in BACKBONES:
            raise ValueError(f"backbone must be one of {list(BACKBONES)}, got {backbone}")
        if fusion not in ("attention", "conv"):
            raise ValueError(f"fusion must be 'attention' or 'conv', got {fusion}")
        self.encoder = smp.encoders.get_encoder(BACKBONES[backbone], in_channels=3, depth=5,
                                                weights="imagenet" if pretrained else None)
        # Encoder features 1..5 (1/2 .. 1/32); ConvNeXt has no 1/2 map (0 channels) -> skipped.
        self.stages = [i for i, c in enumerate(self.encoder.out_channels) if i > 0 and c > 0]
        channels = [self.encoder.out_channels[i] for i in self.stages]
        self.stem = nn.Sequential(ConvBNReLU(3, 32), ConvBNReLU(32, 32)) if full_res_stem else None
        if self.stem is not None:
            channels = [32] + channels
        self.attention = nn.ModuleList(SCSE(c) for c in channels) if side_attention else None
        self.side = nn.ModuleList(nn.Conv2d(c, 1, 1) for c in channels)
        self.fusion = fusion
        if fusion == "attention":
            self.fuse = AttentionFusion(channels)
        else:                                          # DeepCrack's fixed 1x1 fusion
            self.fuse = nn.Conv2d(len(channels), 1, 1)
            nn.init.constant_(self.fuse.weight, 1.0 / len(channels))
            nn.init.zeros_(self.fuse.bias)
        if guided_filter:
            guide_in = 32 if self.stem is not None else 3
            self.guide = nn.Sequential(nn.Conv2d(guide_in, 16, 1), nn.ReLU(inplace=True), nn.Conv2d(16, 1, 1))
            self.guided_filter = GuidedFilter(gf_radius, gf_eps)
        else:
            self.guide = self.guided_filter = None

    def forward(self, x: torch.Tensor):
        height, width = x.shape[-2:]
        pad_h, pad_w = -height % 32, -width % 32        # the encoders downsample 5 times
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        out = self._forward(x)
        if pad_h or pad_w:
            if self.training:
                return out[0][..., :height, :width], [s[..., :height, :width] for s in out[1]]
            return out[..., :height, :width]
        return out

    def _forward(self, x: torch.Tensor):
        size = x.shape[-2:]
        encoded = self.encoder(x)
        features = [encoded[i] for i in self.stages]
        if self.stem is not None:
            full = self.stem(x)
            features = [full] + features
        if self.attention is not None:
            features = [attention(f) for attention, f in zip(self.attention, features)]
        sides = [F.interpolate(side(f), size=size, mode="bilinear", align_corners=False)
                 for side, f in zip(self.side, features)]
        if self.fusion == "attention":
            fused = self.fuse(features, sides)
        else:
            fused = self.fuse(torch.cat(sides, 1))
        if self.guided_filter is not None:
            guide = self.guide(full if self.stem is not None else x)
            fused = self.guided_filter(guide, fused).to(sides[0].dtype)
        if self.training:
            return fused, sides
        return fused
