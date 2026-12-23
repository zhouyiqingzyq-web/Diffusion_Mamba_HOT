"""KPF4 native HSI, joint ViT, fixed spectral slots, causal visual state."""
import torch
from torch import nn

from .hierarchical import NativeHierarchicalBandStem
from .hsi import EnhancedConditioner, grid
from .pretrained_vit import PretrainedJointViT
from .spectral_grouping import TemplateSpectralGroups


class KPF4Conditioner(EnhancedConditioner):
    def __init__(self, cfg):
        super().__init__(cfg)
        dim = cfg["dim"]
        self.stem = NativeHierarchicalBandStem(dim, cfg["patch"], cfg["stem_dims"], cfg["stem_depths"])
        self.groups = TemplateSpectralGroups(dim, cfg["spectral_groups"], cfg.get("group_entropy_weight", 0))
        self.blocks = nn.ModuleList()
        if cfg.get("vit_source", "mae") == "dassp_vipt":
            from .dassp_vipt import DaSSPViPT
            self.vit = DaSSPViPT(dim, cfg["template_size"], cfg["search_size"])
        else:
            self.vit = PretrainedJointViT(dim)
        self.type_embed = nn.Parameter(torch.randn(2, dim) * .02)
        self.output_norm = nn.LayerNorm(dim)

    def forward(self, batch):
        cached = batch.get("template_cache")
        if cached is not None and self.training:
            raise ValueError("template cache is inference-only")
        z, hz, wz = cached if cached is not None else self.encode_template(batch["z"], batch["zm"], batch["zw"])
        x, hx, wx = self.stem(batch["x"], batch["xm"], batch["xw"])
        z, x, zp, xp, aux, stats, zg, xg, weights, center = self.groups(
            z, x, batch["zm"], batch["xm"], batch["zw"], batch["xw"], hz, wz)
        z = self.norm(z + zp + self.pos(grid(hz, wz, z.device, z.dtype)) + self.type_embed[0])
        x = self.norm(x + xp + self.pos(grid(hx, wx, x.device, x.dtype)) + self.type_embed[1])
        z = self.domain(z, batch["zm"], batch["zw"])
        x = self.domain(x, batch["xm"], batch["xw"])

        def stage_callback(stage, z_now, x_now):
            nonlocal xg
            xg, x_now, _ = self.group_prompts[stage](zg, xg, z_now, x_now, weights, hz, wz)
            return z_now, x_now

        if self.c.get("vit_source", "mae") == "dassp_vipt":
            z, x, zhw, xhw = self.vit(batch["zfc"], batch["xfc"], z, x,
                                      stage_callback, batch["z"], batch["x"])
        else:
            z, x, zhw, xhw = self.vit(batch["zfc"], batch["xfc"], z, x, stage_callback)
        if zhw != (hz, wz) or xhw != (hx, wx):
            raise ValueError("native/ViT patch geometry mismatch")
        z, x = self.output_norm(z), self.output_norm(x)
        anchor = (zg * center[:, None, :, None]).sum(2)
        x, next_state = self.temporal(x, batch.get("visual_state"), batch.get("visual_valid"),
                                      group_maps=xg, template_groups=anchor)
        return {"feat": x, "template": z, "groups": xg,
                "tokens": next_state.tokens, "h": hx, "w": wx, "template_hw": (hz, wz),
                "next_state": next_state, "aux": aux, "stats": stats}
