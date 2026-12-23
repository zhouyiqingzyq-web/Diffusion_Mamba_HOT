"""Joint ViT-B/16 with verified MAE-format weights and four native adapters."""
import hashlib
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

from .spatial_prior import PlainViTBlock


class SpatialSpectralAdapter(nn.Module):
    """Use current FalseColor spatial Q/K to read aligned native HSI V."""
    def __init__(self, native_dim, qk_dim=8):
        super().__init__()
        self.q = nn.Linear(768, qk_dim)
        self.k = nn.Linear(768, qk_dim)
        self.v = nn.Linear(native_dim, native_dim)
        self.scale = qk_dim ** -0.5

    def forward(self, spatial, native):
        if spatial.shape[:2] != native.shape[:2]:
            raise ValueError("FalseColor/native token grids differ")
        scores = self.q(spatial) @ self.k(spatial).transpose(-1, -2) * self.scale
        return scores.float().softmax(-1).to(native.dtype) @ self.v(native)


class PretrainedJointViT(nn.Module):
    def __init__(self, dim=128):
        super().__init__()
        self.patch = nn.Conv2d(3, 768, 16, stride=16)
        self.cls = nn.Parameter(torch.zeros(1, 1, 768))
        self.pos = nn.Parameter(torch.zeros(1, 197, 768))
        self.type_embed = nn.Parameter(torch.zeros(2, 768))
        self.blocks = nn.ModuleList(PlainViTBlock(768, 12) for _ in range(12))
        self.norm = nn.LayerNorm(768, eps=1e-6)
        self.stage_in = nn.ModuleList(nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 768)) for _ in range(4))
        self.stage_out = nn.ModuleList(nn.Sequential(nn.LayerNorm(768), nn.Linear(768, dim)) for _ in range(4))
        self.spatial_spectral = nn.ModuleList(SpatialSpectralAdapter(dim) for _ in range(4))
        self.register_buffer("loaded", torch.tensor(False), persistent=True)
        self.pretrain_sha256 = None

    def freeze_early(self):
        for module in (self.patch, *self.blocks[:8]):
            module.requires_grad_(False)
        self.cls.requires_grad_(False)
        self.pos.requires_grad_(False)

    def load_local(self, path):
        path = Path(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        obj = torch.load(path, map_location="cpu", weights_only=True)
        src = obj.get("model", obj)
        if not isinstance(src, dict):
            raise ValueError("expected MAE ViT model state dictionary")
        mapping = {"patch.weight": "patch_embed.proj.weight", "patch.bias": "patch_embed.proj.bias",
                   "cls": "cls_token", "pos": "pos_embed", "norm.weight": "norm.weight",
                   "norm.bias": "norm.bias"}
        suffixes = {"norm1.weight": "norm1.weight", "norm1.bias": "norm1.bias",
                    "norm2.weight": "norm2.weight", "norm2.bias": "norm2.bias",
                    "attn.in_proj_weight": "attn.qkv.weight", "attn.in_proj_bias": "attn.qkv.bias",
                    "attn.out_proj.weight": "attn.proj.weight", "attn.out_proj.bias": "attn.proj.bias",
                    "mlp.0.weight": "mlp.fc1.weight", "mlp.0.bias": "mlp.fc1.bias",
                    "mlp.2.weight": "mlp.fc2.weight", "mlp.2.bias": "mlp.fc2.bias"}
        for i in range(12):
            for target, source in suffixes.items():
                mapping[f"blocks.{i}.{target}"] = f"blocks.{i}.{source}"
        own = self.state_dict()
        with torch.no_grad():
            for target, source in mapping.items():
                if source not in src or src[source].shape != own[target].shape:
                    raise ValueError(f"missing or incompatible ViT weight {source}")
                if not torch.isfinite(src[source]).all():
                    raise ValueError(f"nonfinite ViT weight {source}")
                own[target].copy_(src[source])
            self.loaded.fill_(True)
        self.pretrain_sha256 = digest
        self.freeze_early()
        return {"sha256": digest, "mapped_tensors": len(mapping),
                "source_tensors": len(src), "frozen_blocks": 8, "trainable_blocks": 4}

    def _position(self, h, w):
        position = self.pos[:, 1:].transpose(1, 2).reshape(1, 768, 14, 14)
        return F.interpolate(position, (h, w), mode="bicubic", align_corners=False).flatten(2).transpose(1, 2)

    def _embed(self, fc):
        if fc.ndim != 4 or fc.shape[1] != 3 or not torch.isfinite(fc).all():
            raise ValueError("ViT requires finite paired RGB FalseColor")
        patch = self.patch(fc)
        h, w = patch.shape[-2:]
        return patch.flatten(2).transpose(1, 2) + self._position(h, w), h, w

    def forward(self, zfc, xfc, native_z, native_x, stage_callback):
        if not bool(self.loaded):
            raise RuntimeError("KPF4 requires verified pretrained ViT weights")
        z, hz, wz = self._embed(zfc)
        x, hx, wx = self._embed(xfc)
        if z.shape[1] != native_z.shape[1] or x.shape[1] != native_x.shape[1]:
            raise ValueError("ViT/native grid mismatch")
        b, nz, nx = z.shape[0], z.shape[1], x.shape[1]
        tokens = torch.cat((self.cls.expand(b, -1, -1) + self.pos[:, :1],
                            z + self.type_embed[0], x + self.type_embed[1]), 1)
        for stage in range(4):
            spatial = tokens[:, 1:]
            az = self.spatial_spectral[stage](spatial[:, :nz], native_z)
            ax = self.spatial_spectral[stage](spatial[:, nz:], native_x)
            inject = torch.cat((az, ax), 1)
            tokens = torch.cat((tokens[:, :1], spatial + self.stage_in[stage](inject)), 1)
            for block in self.blocks[stage * 3:(stage + 1) * 3]:
                tokens = block(tokens)
            features = self.norm(tokens) if stage == 3 else tokens
            projected = self.stage_out[stage](features[:, 1:])
            native_z, native_x = stage_callback(stage, native_z + projected[:, :nz],
                                                native_x + projected[:, nz:])
        return native_z, native_x, (hz, wz), (hx, wx)
