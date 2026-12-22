"""KPF3 dense diffusion decoder: per-layer memory attention, Mamba and local FFN."""
import torch
from torch import nn
import torch.nn.functional as F

from ..backbones.hsi import grid
from ..layers.mixer import Mixer
from .conditional import LocalGatedFFN, spatial_order


class MemoryAssembler(nn.Module):
    def __init__(self, dim, groups, pool):
        super().__init__()
        self.groups = groups
        self.pool = tuple(pool)
        self.type_embed = nn.Parameter(torch.randn(3, dim) * 0.02)
        self.slot_embed = nn.Embedding(groups, dim)
        self.position = nn.Linear(2, dim)

    def forward(self, bundle):
        feat, z, xg, tokens = (bundle[k] for k in ("feat", "template", "groups", "tokens"))
        b, g, n, d = xg.shape
        h, w = bundle["h"], bundle["w"]
        if g != self.groups or n != h * w or tokens.shape != (b, g, d):
            raise ValueError("decoder memory feature shape mismatch")
        # Template stem is 1/16 of the template image; its grid is square for
        # the formal recipe, but use the supplied template shape when available.
        hz, wz = bundle.get("template_hw", (int(z.shape[1] ** 0.5),) * 2)
        if hz * wz != z.shape[1]:
            raise ValueError("template grid shape mismatch")
        z_mem = z + self.type_embed[0] + self.position(grid(hz, wz, z.device, z.dtype))
        p = F.adaptive_avg_pool2d(xg.reshape(b * g, h, w, d).permute(0, 3, 1, 2), self.pool)
        p = p.flatten(2).transpose(1, 2).reshape(b, g, self.pool[0] * self.pool[1], d)
        slots = self.slot_embed(torch.arange(g, device=feat.device))
        p = p + slots[None, :, None] + self.type_embed[1]
        p = p + self.position(grid(*self.pool, feat.device, feat.dtype)).reshape(1, 1, -1, d)
        h_mem = tokens + slots[None] + self.type_embed[2]
        return torch.cat((z_mem, p.flatten(1, 2), h_mem), dim=1)


class MultiConditionLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg["dim"]
        self.heads = cfg["heads"]
        self.cond = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d))
        self.time = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))
        self.norm_cross = nn.LayerNorm(d)
        self.norm_mamba = nn.LayerNorm(d)
        self.norm_ff = nn.LayerNorm(d)
        self.memory_norm = nn.LayerNorm(d)
        self.q_proj = nn.Linear(d, d)
        self.k_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)
        self.attn_out = nn.Linear(d, d)
        self.mixer = Mixer(cfg)
        self.ff = LocalGatedFFN(d, cfg["ff_mult"])

    def prepare(self, visual, memory):
        a, b = self.cond(visual).chunk(2, -1)
        mem = self.memory_norm(memory)
        return a, b, self.k_proj(mem), self.v_proj(mem)

    def forward(self, hidden, timestep, visual, memory, hw, axis, cache=None):
        a, b, key, value = self.prepare(visual, memory) if cache is None else cache
        sc, bc, sm, bm, sf, bf = self.time(timestep).chunk(6, -1)
        q = self.norm_cross(hidden) * (1 + a + sc[:, None]) + b + bc[:, None]
        bsz, nq, dim = q.shape
        q = self.q_proj(q).reshape(bsz, nq, self.heads, dim // self.heads).transpose(1, 2)
        k = key.reshape(bsz, -1, self.heads, dim // self.heads).transpose(1, 2)
        v = value.reshape(bsz, -1, self.heads, dim // self.heads).transpose(1, 2)
        attended = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(bsz, nq, dim)
        hidden = hidden + self.attn_out(attended)
        u = self.norm_mamba(hidden) * (1 + a + sm[:, None]) + b + bm[:, None]
        order = spatial_order(*hw, axis, hidden.device)
        hidden = hidden + self.mixer(u[:, order])[:, order.argsort()]
        u = self.norm_ff(hidden) * (1 + sf[:, None]) + bf[:, None]
        return hidden + self.ff(u, hw)
