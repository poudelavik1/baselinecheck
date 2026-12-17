"""FlexiCrackNet (Wan et al., 2025, arXiv:2501.18855): a U-Net crack branch whose encoder is fused,
at every stage, with general features from the frozen CNN image encoder of EdgeSAM.

No official code was released, so this is a re-implementation from the paper. What the paper fixes:
  * two encoders run on the same image: a trainable crack-specific U-Net encoder and EdgeSAM's
    CNN encoder (RepViT-M1, distilled from SAM ViT-H), FROZEN, used at the input resolution
    (no resize to SAM's 1024 x 1024, which is what makes the pipeline "flexible");
  * 5 encoder stages (4 downsamplings); at each one the EdgeSAM feature is aligned with
    Eq. (1)  F_scaled = PwConv(Reshape(F_general))  and fused with the crack feature by IGAM;
  * IGAM: concat (2C) -> IIM [PwConv -> GroupNorm -> ReLU, then two branches PwConv -> GroupNorm ->
    Sigmoid] gives a mask for the general feature and one for the crack feature; the two modulated
    maps are added, plus a residual connection to the crack feature;
  * the fused feature continues down the crack encoder; a U-Net decoder with skips; BCE + Dice.

What the paper leaves open, and the choice made here (all marked "assumption" below):
  * crack branch: the standard U-Net (DoubleConv = 2 x [3x3 conv, BN, ReLU], max-pool down,
    bilinear up, widths 64-128-256-512-512), as the paper names U-Net its baseline;
  * which EdgeSAM map feeds which stage. The U-Net stages sit at strides 1, 2, 4, 8, 16; EdgeSAM's
    maps at strides 2, 4, 8, 16, 32. Each U-Net stage takes the EdgeSAM map one stride coarser,
    upsampled x2 bilinearly ("Reshape"): patch-embed half (24 ch, /2), stage 0 (48, /4),
    stage 1 (96, /8), the SAM-distilled neck embedding (256, /16), stage 3 (384, /32);
  * IGAM: masks multiply their feature, F = M_g * F_g + M_c * F_c + F_c; the IIM reduction width is
    C; the "split" is two separate 1x1 heads; GroupNorm with up to 32 groups.
  * output head: 1x1 conv to one logit map. No deep supervision (the paper has none).

Benchmark contract: the registry wraps this network with ImageNet normalization (the same
normalization EdgeSAM was trained with), so it receives RGB in [0, 1]; engine.py pads H, W to /32.
Output (N, 1, H, W) logits. The frozen encoder is kept in eval mode and run without gradients.

The RepViT-M1 encoder below is copied from the official EdgeSAM code
(https://github.com/chongzhou96/EdgeSAM, edge_sam/modeling/rep_vit.py and common.py, with timm's SE block,
commit d24d996) with the classification-only parts removed; module names are unchanged so the
released checkpoint loads with strict=True. That code is under the S-Lab License 1.0:
    Copyright 2022 S-Lab. Redistribution and use for non-commercial purpose in source and binary
    forms, with or without modification, are permitted provided that the copyright notice, the
    conditions and the disclaimer of the S-Lab License 1.0 are retained.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

EDGESAM_URL = "https://huggingface.co/spaces/chongzhou/EdgeSAM/resolve/main/weights/edge_sam.pth"


# --------------------------------------------------------------------------- #
# EdgeSAM image encoder: RepViT-M1 with the stage-2/3 fusion and the SAM neck (fuse=True)
# --------------------------------------------------------------------------- #
M1_CFGS = [  # k, t, c, SE, HS, s
    [3, 2, 48, 1, 0, 1], [3, 2, 48, 0, 0, 1], [3, 2, 48, 0, 0, 1],
    [3, 2, 96, 0, 0, 2], [3, 2, 96, 1, 0, 1], [3, 2, 96, 0, 0, 1], [3, 2, 96, 0, 0, 1],
    [3, 2, 192, 0, 1, 2], [3, 2, 192, 1, 1, 1], [3, 2, 192, 0, 1, 1], [3, 2, 192, 1, 1, 1],
    [3, 2, 192, 0, 1, 1], [3, 2, 192, 1, 1, 1], [3, 2, 192, 0, 1, 1], [3, 2, 192, 1, 1, 1],
    [3, 2, 192, 0, 1, 1], [3, 2, 192, 1, 1, 1], [3, 2, 192, 0, 1, 1], [3, 2, 192, 1, 1, 1],
    [3, 2, 192, 0, 1, 1], [3, 2, 192, 1, 1, 1], [3, 2, 192, 0, 1, 1], [3, 2, 192, 0, 1, 1],
    [3, 2, 384, 0, 1, 2], [3, 2, 384, 1, 1, 1], [3, 2, 384, 0, 1, 1],
]


def _make_divisible(v, divisor, min_value=None):
    min_value = min_value or divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    return new_v + divisor if new_v < 0.9 * v else new_v


class SqueezeExcite(nn.Module):
    """timm's SqueezeExcite (= SEModule, rd_divisor 8, no rounding limit), which EdgeSAM imports;
    same parameter names (fc1, fc2), so the checkpoint loads without timm."""

    def __init__(self, channels, rd_ratio=1 / 16, rd_divisor=8):
        super().__init__()
        rd_channels = max(rd_divisor, int(channels * rd_ratio + rd_divisor / 2) // rd_divisor * rd_divisor)
        self.fc1 = nn.Conv2d(channels, rd_channels, 1, bias=True)
        self.bn = nn.Identity()
        self.act = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(rd_channels, channels, 1, bias=True)

    def forward(self, x):
        x_se = self.act(self.bn(self.fc1(x.mean((2, 3), keepdim=True))))
        return x * self.fc2(x_se).sigmoid()


class Conv2d_BN(nn.Sequential):
    def __init__(self, a, b, ks=1, stride=1, pad=0, dilation=1, groups=1, bn_weight_init=1):
        super().__init__()
        self.add_module("c", nn.Conv2d(a, b, ks, stride, pad, dilation, groups, bias=False))
        self.add_module("bn", nn.BatchNorm2d(b))
        nn.init.constant_(self.bn.weight, bn_weight_init)
        nn.init.constant_(self.bn.bias, 0)


class Residual(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return x + self.m(x)


class RepVGGDW(nn.Module):
    def __init__(self, ed):
        super().__init__()
        self.conv = Conv2d_BN(ed, ed, 3, 1, 1, groups=ed)
        self.conv1 = Conv2d_BN(ed, ed, 1, 1, 0, groups=ed)
        self.dim = ed

    def forward(self, x):
        return self.conv(x) + self.conv1(x) + x


class RepViTBlock(nn.Module):
    def __init__(self, inp, hidden_dim, oup, kernel_size, stride, use_se):
        super().__init__()
        if stride == 2:
            self.token_mixer = nn.Sequential(
                Conv2d_BN(inp, inp, kernel_size, stride, (kernel_size - 1) // 2, groups=inp),
                SqueezeExcite(inp, 0.25) if use_se else nn.Identity(),
                Conv2d_BN(inp, oup, ks=1, stride=1, pad=0))
            self.channel_mixer = Residual(nn.Sequential(
                Conv2d_BN(oup, 2 * oup, 1, 1, 0), nn.GELU(), Conv2d_BN(2 * oup, oup, 1, 1, 0, bn_weight_init=0)))
        else:
            assert inp == oup
            self.token_mixer = nn.Sequential(RepVGGDW(inp), SqueezeExcite(inp, 0.25) if use_se else nn.Identity())
            self.channel_mixer = Residual(nn.Sequential(
                Conv2d_BN(inp, hidden_dim, 1, 1, 0), nn.GELU(), Conv2d_BN(hidden_dim, oup, 1, 1, 0, bn_weight_init=0)))

    def forward(self, x):
        return self.channel_mixer(self.token_mixer(x))


class LayerNorm2d(nn.Module):
    def __init__(self, num_channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x):
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class UpSampleLayer(nn.Module):
    def __init__(self, factor=2, mode="bicubic"):
        super().__init__()
        self.factor, self.mode = factor, mode

    def forward(self, x):
        return F.interpolate(x, scale_factor=self.factor, mode=self.mode, align_corners=False)


class OpSequential(nn.Module):
    def __init__(self, op_list):
        super().__init__()
        self.op_list = nn.ModuleList([op for op in op_list if op is not None])

    def forward(self, x):
        for op in self.op_list:
            x = op(x)
        return x


class EdgeSAMEncoder(nn.Module):
    """EdgeSAM's image encoder; forward returns the 5 maps used by FlexiCrackNet (strides 2-32)."""

    channels = (24, 48, 96, 256, 384)

    def __init__(self, upsample_mode="bicubic"):
        super().__init__()
        c0 = M1_CFGS[0][2]
        layers = [nn.Sequential(Conv2d_BN(3, c0 // 2, 3, 2, 1), nn.GELU(), Conv2d_BN(c0 // 2, c0, 3, 2, 1))]
        self.stage_idx, prev_c, input_channel = [], c0, c0
        for idx, (k, t, c, use_se, _use_hs, s) in enumerate(M1_CFGS):
            output_channel = _make_divisible(c, 8)
            exp_size = _make_divisible(input_channel * t, 8)
            if c != prev_c:
                self.stage_idx.append(idx - 1)
                prev_c = c
            layers.append(RepViTBlock(input_channel, exp_size, output_channel, k, s, use_se))
            input_channel = output_channel
        self.stage_idx.append(idx)   # [2, 6, 21, 25]: last block of stages 0-3
        self.features = nn.ModuleList(layers)
        self.fuse_stage2 = nn.Conv2d(192, 256, kernel_size=1, bias=False)
        self.fuse_stage3 = OpSequential([nn.Conv2d(384, 256, kernel_size=1, bias=False),
                                         UpSampleLayer(factor=2, mode=upsample_mode)])
        self.neck = nn.Sequential(nn.Conv2d(256, 256, kernel_size=1, bias=False), LayerNorm2d(256),
                                  nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False), LayerNorm2d(256))

    def forward(self, x):
        embed = self.features[0]
        half = embed[1](embed[0](x))            # 24 ch, /2
        x = embed[2](half)                      # 48 ch, /4
        stages = []
        for idx, block in enumerate(self.features[1:]):
            x = block(x)
            if idx in self.stage_idx:
                stages.append(x)                # 48 /4, 96 /8, 192 /16, 384 /32
        neck = self.neck(self.fuse_stage2(stages[2]) + self.fuse_stage3(stages[3]))   # 256 ch, /16
        return [half, stages[0], stages[1], neck, stages[3]]


def edgesam_checkpoint(path: str | None = None, download: bool = True) -> Path:
    """Local EdgeSAM checkpoint: `path`, else $EDGESAM_CHECKPOINT, else $WEIGHTS_CACHE/edgesam/edge_sam.pth.
    Downloaded there on first use unless OFFLINE=1 (compute nodes): run scripts/download_weights.py first."""
    if path or os.environ.get("EDGESAM_CHECKPOINT"):
        target = Path(path or os.environ["EDGESAM_CHECKPOINT"]).expanduser()
    else:
        cache = os.environ.get("WEIGHTS_CACHE") or os.environ.get("TORCH_HOME") or str(Path.home() / ".cache" / "torch")
        target = Path(cache).expanduser() / "edgesam" / "edge_sam.pth"
    if not target.is_file():
        if os.environ.get("OFFLINE") == "1" or not download:
            raise FileNotFoundError(
                f"EdgeSAM checkpoint not found: {target}. On the login node run "
                f"`python scripts/download_weights.py --models flexicracknet` (or download {EDGESAM_URL}).")
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(EDGESAM_URL, str(target))
    return target


def load_edgesam_encoder(encoder: EdgeSAMEncoder, checkpoint: Path) -> None:
    state = torch.load(checkpoint, map_location="cpu")
    state = state.get("model", state)
    prefix = "image_encoder."
    encoder_state = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)} or state
    encoder.load_state_dict(encoder_state, strict=True)


# --------------------------------------------------------------------------- #
# FlexiCrackNet
# --------------------------------------------------------------------------- #
def _groups(channels: int) -> int:
    return next(g for g in (32, 16, 8, 4, 2, 1) if channels % g == 0)


class DoubleConv(nn.Sequential):
    def __init__(self, in_ch, out_ch, mid_ch=None):
        mid_ch = mid_ch or out_ch
        super().__init__(
            nn.Conv2d(in_ch, mid_ch, 3, padding=1, bias=False), nn.BatchNorm2d(mid_ch), nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))


class IIM(nn.Module):
    """Information interaction module: two attention masks from the concatenated features (Fig. 4)."""

    def __init__(self, channels):
        super().__init__()
        self.reduce = nn.Sequential(nn.Conv2d(2 * channels, channels, 1, bias=False),
                                    nn.GroupNorm(_groups(channels), channels), nn.ReLU(inplace=True))
        self.general_head = nn.Sequential(nn.Conv2d(channels, channels, 1, bias=False),
                                          nn.GroupNorm(_groups(channels), channels), nn.Sigmoid())
        self.crack_head = nn.Sequential(nn.Conv2d(channels, channels, 1, bias=False),
                                        nn.GroupNorm(_groups(channels), channels), nn.Sigmoid())

    def forward(self, crack, general):
        shared = self.reduce(torch.cat([general, crack], dim=1))
        return self.general_head(shared), self.crack_head(shared)


class IGAM(nn.Module):
    """Information-interaction gated attention: aligns the general feature (Eq. 1) and gates both."""

    def __init__(self, general_channels, channels):
        super().__init__()
        self.align = nn.Conv2d(general_channels, channels, 1)   # PwConv of Eq. (1)
        self.iim = IIM(channels)

    def forward(self, crack, general):
        general = F.interpolate(general, size=crack.shape[-2:], mode="bilinear", align_corners=False)  # Reshape
        general = self.align(general.to(crack.dtype))
        mask_general, mask_crack = self.iim(crack, general)
        return mask_general * general + mask_crack * crack + crack


class Up(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.conv = DoubleConv(in_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([skip, x], dim=1))


class FlexiCrackNet(nn.Module):
    def __init__(self, base: int = 64, pretrained: bool = True, checkpoint: str | None = None,
                 fusion: str = "igam", sam_input_scale: float = 1.0):
        super().__init__()
        widths = [base, base * 2, base * 4, base * 8, base * 8]     # bilinear U-Net
        self.inc = DoubleConv(3, widths[0])
        self.downs = nn.ModuleList([DoubleConv(widths[i], widths[i + 1]) for i in range(4)])
        self.ups = nn.ModuleList([
            Up(widths[4], widths[3], widths[2]),
            Up(widths[2], widths[2], widths[1]),
            Up(widths[1], widths[1], widths[0]),
            Up(widths[0], widths[0], widths[0]),
        ])
        self.head = nn.Conv2d(widths[0], 1, 1)

        self.fusion = fusion            # igam (the paper) | none (plain U-Net, the paper's ablation baseline)
        self.sam_input_scale = sam_input_scale
        if fusion == "igam":
            self.sam = EdgeSAMEncoder()
            if pretrained:
                load_edgesam_encoder(self.sam, edgesam_checkpoint(checkpoint))
            for parameter in self.sam.parameters():
                parameter.requires_grad_(False)
            self.fuse = nn.ModuleList([IGAM(g, c) for g, c in zip(EdgeSAMEncoder.channels, widths)])
        elif fusion != "none":
            raise ValueError(f"fusion must be igam or none, not {fusion!r}")

    def train(self, mode: bool = True):
        super().train(mode)
        if self.fusion == "igam":
            self.sam.eval()             # frozen: BN statistics stay those of EdgeSAM
        return self

    def forward(self, x):
        general = None
        if self.fusion == "igam":
            with torch.no_grad():
                sam_in = x if self.sam_input_scale == 1 else F.interpolate(
                    x, scale_factor=self.sam_input_scale, mode="bilinear", align_corners=False)
                general = self.sam(sam_in)

        skips = []
        feature = self.inc(x)
        for stage in range(5):
            if stage > 0:
                feature = self.downs[stage - 1](F.max_pool2d(feature, 2))
            if general is not None:
                feature = self.fuse[stage](feature, general[stage])
            skips.append(feature)

        out = skips[4]
        for up, skip in zip(self.ups, reversed(skips[:4])):
            out = up(out, skip)
        return self.head(out)
