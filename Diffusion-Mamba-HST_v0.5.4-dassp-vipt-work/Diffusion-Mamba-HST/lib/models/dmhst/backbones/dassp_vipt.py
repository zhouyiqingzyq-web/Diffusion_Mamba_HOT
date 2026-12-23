"""Isolated DaSSP-Net ViPT visual encoder for the KPF4 native spectral path.

The upstream ViPT-B/16 implementation is kept in ``dassp_source``. This
adapter only supplies checked paired inputs, dense stage taps, and a narrow
768-to-KPF4 bridge. Native spectral groups and temporal state stay upstream
of the existing KPF4 decoder.
"""
import hashlib
from pathlib import Path

import torch
from torch import nn

from .dassp_source.vit_ce_prompt_all import vit_base_patch16_224_ce_prompt_all


class DaSSPViPT(nn.Module):
    def __init__(self, dim=128, template_size=128, search_size=256):
        super().__init__()
        if template_size % 16 or search_size % 16:
            raise ValueError("DaSSP ViPT requires stride-16 crop sizes")
        self.vipt = vit_base_patch16_224_ce_prompt_all(
            search_size=(search_size, search_size),
            template_size=(template_size, template_size),
            new_patch_size=16, ce_loc=[3, 6, 9],
            ce_keep_ratio=[1., 1., 1.], prompt_type="vipt_deep")
        self.bridge = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(768), nn.Linear(768, dim)) for _ in range(4))
        self.register_buffer("loaded", torch.tensor(False), persistent=True)
        self.pretrain_sha256 = None

    @property
    def blocks(self):
        return self.vipt.blocks

    def freeze_early(self):
        """Freeze only loaded spatial core; train HSI prompts and bridge."""
        for module in (self.vipt.patch_embed, self.vipt.blocks, self.vipt.norm):
            module.requires_grad_(False)
        for name in ("cls_token", "pos_embed", "pos_embed_z", "pos_embed_x"):
            getattr(self.vipt, name).requires_grad_(False)

    def load_local(self, path):
        path = Path(path)
        hasher = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                hasher.update(block)
        digest = hasher.hexdigest()
        obj = torch.load(path, map_location="cpu", weights_only=True)
        src = obj.get("net", obj.get("state_dict", obj.get("model", obj)))
        if not isinstance(src, dict):
            raise ValueError("DaSSP ViPT prior must contain a tensor state dictionary")
        src = {key.removeprefix("module."): value for key, value in src.items()}
        own = self.vipt.state_dict()
        matched, mismatched = {}, []
        for key, target in own.items():
            source = src.get("backbone." + key)
            if source is None:
                continue
            if not isinstance(source, torch.Tensor) or source.shape != target.shape:
                mismatched.append(key)
                continue
            if not torch.isfinite(source).all():
                raise ValueError(f"nonfinite ViPT prior tensor: {key}")
            matched[key] = source
        core = ["patch_embed.proj.weight", "patch_embed.proj.bias",
                "pos_embed_z", "pos_embed_x", "norm.weight", "norm.bias"]
        core += [f"blocks.{i}.{suffix}" for i in range(12) for suffix in
                 ("norm1.weight", "norm1.bias", "attn.qkv.weight",
                  "attn.qkv.bias", "attn.proj.weight", "attn.proj.bias",
                  "norm2.weight", "norm2.bias", "mlp.fc1.weight",
                  "mlp.fc1.bias", "mlp.fc2.weight", "mlp.fc2.bias")]
        absent = sorted(set(core) - set(matched))
        if absent or any(key in core for key in mismatched):
            raise ValueError(f"incomplete ViPT spatial core: {absent[:8]}, shape: {mismatched[:8]}")
        self.vipt.load_state_dict(matched, strict=False)
        probe = ("patch_embed.proj.weight", "blocks.0.attn.qkv.weight",
                 "blocks.11.mlp.fc2.weight", "pos_embed_x")
        current = self.vipt.state_dict()
        if any(not torch.equal(current[key], matched[key]) for key in probe):
            raise RuntimeError("ViPT prior numerical loading check failed")
        self.loaded.fill_(True)
        self.pretrain_sha256 = digest
        self.freeze_early()
        missing = sorted(set(own) - set(matched))
        unexpected = sorted(set(src) - {"backbone." + key for key in matched})
        groups = {
            "spatial_core": [key for key in matched if key.startswith(("patch_embed.", "blocks.", "norm."))],
            "position": [key for key in matched if key.startswith(("pos_embed", "cls_token"))],
            "hsi_patch": [key for key in matched if key.startswith("patch_embed_prompt_hsi.")],
            "hsi_prompt": [key for key in matched if key.startswith("prompt_hsi_blocks_new.")],
            "domain_adapter": [key for key in matched if key.startswith("prompt_hsi_norms_new.")],
        }
        return {"sha256": digest, "source": str(path.resolve()),
                "source_tensor_count": sum(isinstance(v, torch.Tensor) for v in src.values()),
                "loaded_tensor_count": len(matched),
                "loaded_parameter_count": sum(own[key].numel() for key in matched),
                "module_tensor_counts": {name: len(keys) for name, keys in groups.items()},
                "loaded_keys": sorted(matched), "missing_keys": missing,
                "unexpected_source_keys": unexpected, "shape_mismatch_keys": mismatched,
                "provenance": "user-confirmed ViPT initialization; no HOT2023 validation training; HSI DaSSP modules not pretrained"}

    def forward(self, zfc, xfc, native_z, native_x, stage_callback, z_hsi, x_hsi):
        if not bool(self.loaded):
            raise RuntimeError("DaSSP ViPT requires verified prior loading")
        if zfc.shape[1] != xfc.shape[1] or zfc.shape[1] != 3:
            raise ValueError("ViPT requires paired three-channel FalseColor")
        bands = x_hsi.shape[1]
        if bands not in (15, 16, 25) or z_hsi.shape[1] != bands:
            raise ValueError("ViPT requires one native-band domain per batch")
        if zfc.shape[0] != z_hsi.shape[0] or xfc.shape[0] != x_hsi.shape[0]:
            raise ValueError("FalseColor/HSI batch mismatch")
        if zfc.shape[-2:] != z_hsi.shape[-2:] or xfc.shape[-2:] != x_hsi.shape[-2:]:
            raise ValueError("FalseColor/HSI spatial mismatch")
        if not all(torch.isfinite(t).all() for t in (zfc, xfc, z_hsi, x_hsi)):
            raise ValueError("nonfinite ViPT paired input")
        mean = zfc.new_tensor((.485, .456, .406))[None, :, None, None]
        std = zfc.new_tensor((.229, .224, .225))[None, :, None, None]
        z = torch.cat(((zfc - mean) / std, z_hsi), dim=1)
        x = torch.cat(((xfc - mean) / std, x_hsi), dim=1)
        taps = []
        hooks = [self.vipt.blocks[index].register_forward_hook(
            lambda _module, _args, output: taps.append(output[0]))
            for index in (2, 5, 8, 11)]
        try:
            final, aux = self.vipt(z, x, ce_keep_rate=1.)
        finally:
            for hook in hooks:
                hook.remove()
        nz, nx = native_z.shape[1], native_x.shape[1]
        if final.shape != (z.shape[0], nz + nx, 768) or len(taps) != 4:
            raise ValueError("DaSSP ViPT dense token geometry mismatch")
        if any(t.shape != final.shape for t in taps):
            raise ValueError("DaSSP ViPT stage pruned or reordered the search grid")
        if any(removed is not None for removed in aux["removed_indexes_s"]):
            raise ValueError("DaSSP ViPT candidate pruning must be disabled")
        for stage, tokens in enumerate((*taps[:3], final)):
            projected = self.bridge[stage](tokens)
            native_z, native_x = stage_callback(stage, native_z + projected[:, :nz],
                                                native_x + projected[:, nz:])
        return native_z, native_x, (zfc.shape[-2] // 16, zfc.shape[-1] // 16), \
            (xfc.shape[-2] // 16, xfc.shape[-1] // 16)
