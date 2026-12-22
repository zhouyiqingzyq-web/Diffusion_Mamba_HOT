"""Template-anchored soft spectral slots for KPF4."""
import math
import torch
from torch import nn

from .hsi import grid


class TemplateSpectralGroups(nn.Module):
    def __init__(self, dim, groups, entropy_weight=0.0):
        super().__init__()
        self.groups = groups
        self.entropy_weight = entropy_weight
        self.missing_template = nn.Parameter(torch.zeros(dim))
        self.assignment = nn.Sequential(nn.Linear(dim + 2, dim), nn.LayerNorm(dim),
                                        nn.GELU(), nn.Linear(dim, groups))
        self.native_weight = nn.Linear(dim + 2, 1)
        self.group_gate = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU(), nn.Linear(dim, 1))
        self.group_norm = nn.LayerNorm(dim)

    def forward(self, z, x, zm, xm, zw, xw, hz, wz):
        b, bands, nz, dim = z.shape
        if not bool(zm.any(1).all()) or not bool(xm.any(1).all()):
            raise ValueError("empty spectral band mask")
        pos = grid(hz, wz, z.device, z.dtype)
        center = torch.exp(-((pos - .5).square().sum(-1)) / .10)
        center = center / center.sum(-1, keepdim=True)
        descriptor = (z * center[:, None, :, None]).sum(2)
        # A band absent from the template has no measured descriptor. Its
        # ordinal/wavelength metadata is still known from the sensor layout;
        # search pixels must never determine the fixed slot assignment.
        descriptor = torch.where(zm[:, :, None], descriptor,
                                 self.missing_template.to(descriptor))
        meta = torch.where(zm[:, :, None], zw, xw)
        source = torch.cat((descriptor, meta), -1)
        assign = self.assignment(source).softmax(-1)
        # Slot probabilities are computed from the template alone. Search band
        # availability changes only the normalization, not slot identity.
        def aggregate(tokens, mask):
            weighted = assign * mask[:, :, None]
            weighted = weighted / weighted.sum(1, keepdim=True).clamp_min(1e-6)
            grouped = torch.einsum("bcg,bcnd->bgnd", weighted, tokens)
            score = self.native_weight(source).squeeze(-1)
            score = score.masked_fill(~mask, torch.finfo(score.dtype).min).softmax(1)
            native = torch.einsum("bc,bcnd->bnd", score, tokens)
            return grouped, native
        zg, zn = aggregate(z, zm)
        xg, xn = aggregate(x, xm)
        group_weight = self.group_gate(torch.cat((zg.mean(2), xg.mean(2)), -1)).squeeze(-1).softmax(-1)
        zp = self.group_norm((zg * group_weight[:, :, None, None]).sum(1))
        xp = self.group_norm((xg * group_weight[:, :, None, None]).sum(1))
        mass = (assign * zm[:, :, None]).sum(1) / zm.sum(1, keepdim=True)
        entropy = -(assign.float() * assign.float().clamp_min(1e-8).log()).sum(-1)
        entropy = (entropy * zm).sum(1) / zm.sum(1)
        entropy = entropy / max(math.log(self.groups), 1e-6)
        aux = (mass - 1 / self.groups).square().mean() + self.entropy_weight * entropy.mean()
        stats = {"group_mass": mass.detach(), "group_entropy": entropy.detach(),
                 "group_weights": group_weight.detach(), "template_assignment": assign.detach()}
        return zn, xn, zp, xp, aux, stats, zg, xg, group_weight, center
