"""Native-band hierarchical patch stem for KPF3.

Every physical band uses the same weights.  Two 2x2 merges turn stride-4
subpatches into stride-16 outer patches without discarding band identity.
"""
import torch
from torch import nn


class ResidualMLP(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 2 * dim),
                                 nn.GELU(), nn.Linear(2 * dim, dim))

    def forward(self, x):
        return x + self.net(x)


class Merge2(nn.Module):
    def __init__(self, src, dst):
        super().__init__()
        self.norm = nn.LayerNorm(4 * src)
        self.project = nn.Linear(4 * src, dst)

    def forward(self, x):
        if x.shape[1] % 2 or x.shape[2] % 2:
            raise ValueError("hierarchical merge needs even spatial dimensions")
        # Tensor slots are top-left, top-right, bottom-left, bottom-right.
        x = torch.cat((x[:, 0::2, 0::2], x[:, 0::2, 1::2],
                       x[:, 1::2, 0::2], x[:, 1::2, 1::2]), dim=-1)
        return self.project(self.norm(x))


class NativeHierarchicalBandStem(nn.Module):
    def __init__(self, dim=128, patch=16, dims=(32, 64, 128), depths=(2, 2)):
        super().__init__()
        if patch != 16 or len(dims) != 3 or len(depths) != 2 or dims[-1] != dim:
            raise ValueError("KPF3 stem requires patch16 and three compatible stages")
        if any(int(v) < 1 for v in (*dims, *depths)):
            raise ValueError("stem dimensions and depths must be positive")
        self.patch = nn.Conv2d(1, dims[0], 4, stride=4)
        self.stage0 = nn.Sequential(*(ResidualMLP(dims[0]) for _ in range(depths[0])))
        self.merge0 = Merge2(dims[0], dims[1])
        self.stage1 = nn.Sequential(*(ResidualMLP(dims[1]) for _ in range(depths[1])))
        self.merge1 = Merge2(dims[1], dims[2])
        self.wave = nn.Sequential(nn.Linear(2, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.norm = nn.LayerNorm(dim)

    def forward(self, image, band_mask, wave):
        b, c, height, width = image.shape
        if band_mask.shape != (b, c) or wave.shape != (b, c, 2):
            raise ValueError("band metadata shape mismatch")
        if not bool(band_mask.any(1).all()) or height % 16 or width % 16:
            raise ValueError("empty physical band or crop not divisible by 16")
        clean = image.masked_fill(~band_mask[:, :, None, None], 0).reshape(b * c, 1, height, width)
        x = self.patch(clean).permute(0, 2, 3, 1)
        x = self.merge0(self.stage0(x))
        x = self.merge1(self.stage1(x))
        h, w = x.shape[1:3]
        x = x.reshape(b, c, h * w, -1)
        safe_wave = wave.masked_fill(~band_mask[..., None], 0)
        x = self.norm(x + self.wave(safe_wave)[:, :, None])
        return x.masked_fill(~band_mask[:, :, None, None], 0), h, w
