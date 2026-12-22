"""Progressive group-preserving spectral prompts, independent implementation.

Template/search have the same learned soft group indices. Every group shares
the parameters of this module; no band sorting, hard RGB conversion or box
proposal is involved. A compact template spatial grid bounds attention cost.
"""
import torch
from torch import nn
import torch.nn.functional as F


class GroupPromptInteraction(nn.Module):
    def __init__(self, dim, heads, pool=2):
        super().__init__()
        self.pool = pool
        self.z_norm = nn.LayerNorm(dim)
        self.x_norm = nn.LayerNorm(dim)
        self.cross = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ff = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim),
                                nn.GELU(), nn.Linear(dim, dim))
        self.fuse_norm = nn.LayerNorm(dim)
        # Gradual residual contribution; trainable, never a confidence gate.
        self.scale = nn.Parameter(torch.full((dim,), 0.1))

    def forward(self, zg, xg, z, x, weights, hz, wz):
        b, g, n, d = xg.shape
        # Shared compact template tokens, conditioned on the current depth.
        zkey = self.z_norm(zg + z[:, None]).reshape(b*g, hz*wz, d)
        zkey = F.adaptive_avg_pool2d(zkey.transpose(1, 2).reshape(b*g,d,hz,wz),
                                    (min(self.pool,hz),min(self.pool,wz)))
        zkey = zkey.flatten(2).transpose(1, 2)
        q = self.x_norm(xg + x[:, None]).reshape(b*g,n,d)
        delta = self.cross(q,zkey,zkey,need_weights=False)[0].reshape_as(xg)
        xg = xg + delta
        xg = xg + self.ff(xg)
        prompt = self.fuse_norm((xg * weights[:,:,None,None]).sum(1))
        return xg, x + self.scale * prompt, prompt
