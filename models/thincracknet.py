"""ThinCrackNet: a custom encoder-decoder CNN for thin and sparse crack segmentation.

Why a plain U-Net struggles with thin cracks
  * Cracks are often 1-3 px wide. Each stride-2 step halves them, so after 2-3
    downsamplings a hairline crack has vanished from the feature maps.
  * Cracks are long and thin, while 3x3 kernels see only tiny square patches.
  * Crack pixels are often < 2 % of the image, so the network learns to predict
    "background everywhere" and still gets a low loss.
  * A small gap in a predicted crack barely changes pixel loss but breaks the
    crack into pieces (bad for crack length / width measurement).

How ThinCrackNet addresses them
  1. Full-resolution detail stream: the stem works at the input resolution with
     no early pooling, and its features are passed straight to the last decoder
     stage so 1-px detail is never lost.
  2. Residual blocks + squeeze-and-excitation (SE) channel attention: the
     encoder learns which channels respond to crack texture vs. stains/joints.
  3. Strip (directional) convolutions: 1xk and kx1 kernels (k = 9) see long,
     narrow regions, matching the elongated shape of cracks.
  4. Multi-dilation context module at the bottleneck: dilations 1, 2, 4, 8 +
     global pooling give a large receptive field, so the network can tell a
     crack from crack-like noise using the surrounding surface.
  5. Attention gates on skip connections: the coarse decoder features tell the
     skip which pixels matter, suppressing background texture (sparse cracks).
  6. Deep supervision with multi-scale side outputs fused at the end (as in
     HED / DeepCrack): every decoder stage is forced to predict cracks, which
     speeds training and sharpens thin structures.

Benchmark contract (models/registry.py): the registry wraps this network with
ImageNet normalization, so it receives RGB in [0, 1]; H, W padded to /32 by engine.py.
Output: eval  -> (B, 1, H, W) logits
        train -> deep_supervision=True : (fused_logits, [4 side logits + main head])
                 deep_supervision=False: fused_logits only (benchmark protocol)
Trained from scratch (no pretrained encoder), so `pretrained` is ignored.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_ch, out_ch, k=3, stride=1, dilation=1, groups=1):
        if isinstance(k, int):
            pad = dilation * (k // 2)
        else:  # (kh, kw) for strip kernels
            pad = (dilation * (k[0] // 2), dilation * (k[1] // 2))
        super().__init__(
            nn.Conv2d(in_ch, out_ch, k, stride, pad, dilation=dilation, groups=groups, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class SE(nn.Module):
    """Squeeze-and-excitation channel attention."""

    def __init__(self, ch, r=8):
        super().__init__()
        hidden = max(ch // r, 4)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, ch, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x)


class ResBlock(nn.Module):
    """Residual block (3x3 conv x2 + SE). stride=2 downsamples."""

    def __init__(self, in_ch, out_ch, stride=1, dilation=1):
        super().__init__()
        self.conv1 = ConvBNReLU(in_ch, out_ch, 3, stride)
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 3, 1, dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.se = SE(out_ch)
        self.short = nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.short = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False), nn.BatchNorm2d(out_ch)
            )

    def forward(self, x):
        return F.relu(self.se(self.conv2(self.conv1(x))) + self.short(x), inplace=True)


class StripConv(nn.Module):
    """Directional context for elongated cracks.

    Branch A: 1xk -> kx1, Branch B: kx1 -> 1xk, Branch C: dilated 3x3.
    Summed, projected by 1x1 and added residually.
    """

    def __init__(self, ch, k=9):
        super().__init__()
        mid = max(ch // 2, 8)
        self.reduce = ConvBNReLU(ch, mid, 1)
        self.a = nn.Sequential(ConvBNReLU(mid, mid, (1, k)), ConvBNReLU(mid, mid, (k, 1)))
        self.b = nn.Sequential(ConvBNReLU(mid, mid, (k, 1)), ConvBNReLU(mid, mid, (1, k)))
        self.c = ConvBNReLU(mid, mid, 3, dilation=2)
        self.proj = nn.Sequential(nn.Conv2d(mid, ch, 1, bias=False), nn.BatchNorm2d(ch))

    def forward(self, x):
        y = self.reduce(x)
        y = self.a(y) + self.b(y) + self.c(y)
        return F.relu(x + self.proj(y), inplace=True)


class ContextModule(nn.Module):
    """Multi-dilation context (ASPP-style) for the bottleneck."""

    def __init__(self, ch, dilations=(1, 2, 4, 8)):
        super().__init__()
        mid = ch // 4
        self.branches = nn.ModuleList(
            [ConvBNReLU(ch, mid, 1)] + [ConvBNReLU(ch, mid, 3, dilation=d) for d in dilations[1:]]
        )
        self.gp = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(ch, mid, 1), nn.ReLU(inplace=True))
        self.proj = ConvBNReLU(mid * (len(dilations) + 1), ch, 1)

    def forward(self, x):
        feats = [b(x) for b in self.branches]
        feats.append(self.gp(x).expand(-1, -1, x.shape[2], x.shape[3]))
        return x + self.proj(torch.cat(feats, 1))


class AttentionGate(nn.Module):
    """Additive attention gate (Oktay et al., 2018) on a skip connection."""

    def __init__(self, g_ch, x_ch, inter_ch):
        super().__init__()
        self.wg = nn.Sequential(nn.Conv2d(g_ch, inter_ch, 1, bias=False), nn.BatchNorm2d(inter_ch))
        self.wx = nn.Sequential(nn.Conv2d(x_ch, inter_ch, 1, bias=False), nn.BatchNorm2d(inter_ch))
        self.psi = nn.Sequential(nn.Conv2d(inter_ch, 1, 1), nn.BatchNorm2d(1), nn.Sigmoid())

    def forward(self, g, x):
        a = self.psi(F.relu(self.wg(g) + self.wx(x), inplace=True))
        return x * a


class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, strip=True):
        super().__init__()
        self.gate = AttentionGate(in_ch, skip_ch, max(skip_ch // 2, 8))
        self.fuse = ResBlock(in_ch + skip_ch, out_ch)
        self.strip = StripConv(out_ch) if strip else nn.Identity()

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        skip = self.gate(x, skip)
        return self.strip(self.fuse(torch.cat([x, skip], 1)))


class ThinCrackNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, base=32, dropout=0.1, deep_supervision=True):
        super().__init__()
        self.deep_supervision = deep_supervision
        c0, c1, c2, c3, c4 = base // 2, base, base * 2, base * 4, base * 8

        # --- full-resolution detail stream (no pooling) ---
        self.stem = nn.Sequential(ConvBNReLU(in_channels, c0, 3), ResBlock(c0, c0))
        # --- encoder ---
        self.enc1 = nn.Sequential(ResBlock(c0, c1, stride=2), ResBlock(c1, c1))           # H/2
        self.enc2 = nn.Sequential(ResBlock(c1, c2, stride=2), ResBlock(c2, c2))           # H/4
        self.enc3 = nn.Sequential(ResBlock(c2, c3, stride=2), StripConv(c3))              # H/8
        self.enc4 = nn.Sequential(ResBlock(c3, c4, stride=2), ResBlock(c4, c4, dilation=2),
                                  nn.Dropout2d(dropout))                                   # H/16
        self.context = ContextModule(c4)
        # --- decoder ---
        self.dec3 = DecoderBlock(c4, c3, c3)
        self.dec2 = DecoderBlock(c3, c2, c2)
        self.dec1 = DecoderBlock(c2, c1, c1)
        self.dec0 = DecoderBlock(c1, c0, c0)
        # --- deep supervision side heads + fusion ---
        self.side = nn.ModuleList([nn.Conv2d(c, out_channels, 1) for c in (c3, c2, c1, c0)])
        self.head = nn.Sequential(ConvBNReLU(c0, c0, 3), nn.Conv2d(c0, out_channels, 1))
        self.fuse = nn.Conv2d(out_channels * 5, out_channels, 1)
        # start the fusion as an average so early training is stable
        nn.init.constant_(self.fuse.weight, 1 / 5)
        nn.init.zeros_(self.fuse.bias)
        # crack prior: start with low crack probability (~1 %) -> stable with sparse labels
        for conv in list(self.side) + [self.head[-1]]:
            nn.init.constant_(conv.bias, -4.6)

    def forward(self, x):
        size = x.shape[-2:]
        e0 = self.stem(x)
        e1 = self.enc1(e0)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.context(self.enc4(e3))

        d3 = self.dec3(e4, e3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, e1)
        d0 = self.dec0(d1, e0)

        sides = [
            F.interpolate(head(d), size=size, mode="bilinear", align_corners=False)
            for head, d in zip(self.side, (d3, d2, d1, d0))
        ]
        main = self.head(d0)
        fused = self.fuse(torch.cat(sides + [main], 1))
        if self.training and self.deep_supervision:
            return fused, sides + [main]
        return fused


if __name__ == "__main__":
    m = ThinCrackNet()
    print(f"ThinCrackNet params: {sum(p.numel() for p in m.parameters()) / 1e6:.2f} M")
    m.eval()
    print(m(torch.randn(1, 3, 256, 256)).shape)
    m.train()
    f, s = m(torch.randn(2, 3, 256, 256))
    print(f.shape, [t.shape for t in s])
