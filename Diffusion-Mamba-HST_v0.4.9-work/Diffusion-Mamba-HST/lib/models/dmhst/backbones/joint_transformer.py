"""KPF3 joint template/search encoder with progressive spectral prompts."""
import torch
from torch import nn

from .hierarchical import NativeHierarchicalBandStem
from .hsi import EnhancedConditioner, grid


class JointBlock(nn.Module):
    def __init__(self, dim, heads, ff_mult):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ff = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, ff_mult * dim),
                                nn.GELU(), nn.Linear(ff_mult * dim, dim))
        self.z_prompt = nn.Linear(dim, dim)
        self.x_prompt = nn.Linear(dim, dim)

    def forward(self, z, x, zp, xp):
        nz = z.shape[1]
        tokens = torch.cat((z, x), dim=1)
        prompts = torch.cat((self.z_prompt(zp), self.x_prompt(xp)), dim=1)
        q = self.norm(tokens + prompts)
        tokens = tokens + self.attn(q, q, q, need_weights=False)[0]
        tokens = tokens + self.ff(tokens)
        return tokens[:, :nz], tokens[:, nz:]


class JointConditioner(EnhancedConditioner):
    """Return an explicit feature bundle; cache only the independent template stem."""
    def __init__(self, cfg):
        super().__init__(cfg)
        d = cfg["dim"]
        self.stem = NativeHierarchicalBandStem(d, cfg["patch"], cfg["stem_dims"], cfg["stem_depths"])
        self.blocks = nn.ModuleList(JointBlock(d, cfg["heads"], cfg["ff_mult"])
                                    for _ in range(cfg["cross_depth"]))
        self.type_embed = nn.Parameter(torch.zeros(2, d))
        nn.init.normal_(self.type_embed, std=0.02)
        self.output_norm = nn.LayerNorm(d)

    def forward(self, batch):
        cached = batch.get("template_cache")
        if cached is not None and self.training:
            raise ValueError("template cache is inference-only")
        z, hz, wz = cached if cached is not None else self.encode_template(batch["z"], batch["zm"], batch["zw"])
        if cached is not None and (z.shape != (*batch["zm"].shape, hz * wz, self.c["dim"])
                                   or z.device != batch["x"].device):
            raise ValueError("invalid template cache")
        x, hx, wx = self.stem(batch["x"], batch["xm"], batch["xw"])
        x = self.spectral_scan(x, batch["xm"], batch["xw"])
        z, x, zp, xp, aux, stats, zg, xg, weights, center = self.groups(
            z, x, batch["zm"], batch["xm"], batch["zw"], batch["xw"], hz, wz, return_groups=True)
        z = self.norm(z + zp + self.pos(grid(hz, wz, z.device, z.dtype)) + self.type_embed[0])
        x = self.norm(x + xp + self.pos(grid(hx, wx, x.device, x.dtype)) + self.type_embed[1])
        z = self.domain(z, batch["zm"], batch["zw"])
        x = self.domain(x, batch["xm"], batch["xw"])
        for layer, prompt in zip(self.blocks, self.group_prompts):
            z, x = layer(z, x, zp, xp)
            xg, x, xp = prompt(zg, xg, z, x, weights, hz, wz)
        z, x = self.output_norm(z), self.output_norm(x)
        anchor = (zg * center[:, None, :, None]).sum(2)
        x, next_state = self.temporal(x, batch.get("visual_state"), batch.get("visual_valid"),
                                      group_maps=xg, template_groups=anchor)
        return {"feat": x, "template": z, "groups": xg,
                "tokens": next_state.tokens, "h": hx, "w": wx, "template_hw": (hz, wz),
                "next_state": next_state, "aux": aux, "stats": stats}
