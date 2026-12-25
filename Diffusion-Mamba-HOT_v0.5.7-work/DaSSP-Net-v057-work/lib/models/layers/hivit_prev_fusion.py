"""Lightweight grouped HSI prior and previous-search token memory.

The adapter is deliberately independent from ViPT's RGB/HSI checkpoint.  A
HiViT checkpoint, when supplied, is loaded into this module only with
``strict=False``; missing keys therefore cannot alter the original backbone.
"""
from __future__ import annotations

import os
from typing import Optional
import torch
from torch import nn
import torch.nn.functional as F


class BandGroupedHiViTAdapter(nn.Module):
    def __init__(self, out_dim: int, num_groups: int = 4,
                 ckpt_path: str = '', freeze: bool = True,
                 fuse_init: float = 0.0, group_drop: float = 0.0,
                 freeze_ratio: float = 1.0, unfreeze_last_n_layers: int = 0,
                 prompt_enable: bool = True, adapter_enable: bool = True,
                 interaction_enable: bool = True, adapter_dim: int = 32,
                 interaction_heads: int = 4):
        super().__init__()
        self.out_dim = int(out_dim)
        self.num_groups = max(1, int(num_groups))
        self.group_drop = float(group_drop)
        self.freeze_ratio = float(freeze_ratio)
        if not 0.0 <= self.freeze_ratio <= 1.0:
            raise ValueError('HiViT freeze_ratio must be in [0, 1]')
        self.unfreeze_last_n_layers = max(0, int(unfreeze_last_n_layers))
        self.prompt_enable = bool(prompt_enable)
        self.adapter_enable = bool(adapter_enable)
        self.interaction_enable = bool(interaction_enable)
        hidden = max(8, out_dim // self.num_groups)
        self.group_proj = nn.ModuleList([nn.Conv2d(1, hidden, 3, padding=1)
                                         for _ in range(self.num_groups)])
        self.merge = nn.Conv2d(hidden * self.num_groups, out_dim, 1)
        self.group_prompt = (nn.Parameter(torch.zeros(1, self.num_groups, hidden, 1, 1))
                             if self.prompt_enable else None)
        self.adapter_down = (nn.Conv2d(out_dim, int(adapter_dim), 1)
                             if self.adapter_enable else None)
        self.adapter_up = (nn.Conv2d(int(adapter_dim), out_dim, 1)
                           if self.adapter_enable else None)
        if self.adapter_up is not None:
            nn.init.zeros_(self.adapter_up.weight)
            nn.init.zeros_(self.adapter_up.bias)
        if self.interaction_enable:
            heads = int(interaction_heads)
            if heads < 1 or out_dim % heads:
                raise ValueError('HiViT interaction_heads must divide out_dim')
            self.interaction = nn.MultiheadAttention(out_dim, heads, batch_first=True)
            self.interaction_out = nn.Linear(out_dim, out_dim)
            nn.init.zeros_(self.interaction_out.weight)
            nn.init.zeros_(self.interaction_out.bias)
        else:
            self.interaction = None
            self.interaction_out = None
        self.fuse = nn.Parameter(torch.tensor(float(fuse_init)))
        self.loaded_audit = {'path': ckpt_path or '', 'loaded': False,
                             'source': 'UNVERIFIED/MISSING' if not ckpt_path else 'local checkpoint',
                             'missing': 0, 'unexpected': 0, 'matched': 0,
                             'mismatched': 0}
        if ckpt_path:
            if not os.path.isfile(ckpt_path):
                raise FileNotFoundError(f'HiViT prior checkpoint not found: {ckpt_path}')
            checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)
            state = checkpoint.get('net', checkpoint.get('state_dict',
                                  checkpoint.get('model', checkpoint)))
            # Filter before load_state_dict: strict=False ignores missing or
            # extra names but still raises on a same-name shape mismatch.
            current = self.state_dict()
            normalized = {}
            mismatched = []
            prefixes = ('module.', 'model.', 'net.', 'encoder.body.', 'encoder.',
                        'backbone.', 'body.', 'features.')
            for key, value in state.items():
                key = str(key)
                changed = True
                while changed:
                    changed = False
                    for prefix in prefixes:
                        if key.startswith(prefix):
                            key = key[len(prefix):]
                            changed = True
                            break
                if key not in current:
                    continue
                if not hasattr(value, 'shape') or tuple(value.shape) != tuple(current[key].shape):
                    mismatched.append(key)
                    continue
                normalized[key] = value
            missing, unexpected = self.load_state_dict(normalized, strict=False)
            self.loaded_audit.update(loaded=bool(normalized), matched=len(normalized),
                                     missing=len(missing), unexpected=len(unexpected),
                                     mismatched=len(mismatched))
            print(f'HiViT prior strict=False audit: missing={len(missing)}, '
                  f'unexpected={len(unexpected)}, matched={len(normalized)}, '
                  f'mismatched={len(mismatched)}, missing_first={list(missing)[:4]}, '
                  f'unexpected_first={list(unexpected)[:4]}, '
                  f'mismatched_first={mismatched[:4]}', flush=True)
        self._apply_freeze_policy(bool(freeze))

    def _apply_freeze_policy(self, freeze: bool) -> None:
        """Freeze the grouped body while keeping PEFT layers trainable.

        ``freeze_ratio`` applies to the ordered spectral group projectors and
        ``unfreeze_last_n_layers`` is an explicit small-tail override. Prompt,
        bottleneck adapter, interaction and the zero-gated fusion scalar stay
        trainable when their switches are enabled.
        """
        if not freeze:
            return
        freeze_count = int(round(self.num_groups * self.freeze_ratio))
        for index, module in enumerate(self.group_proj):
            trainable = index >= freeze_count
            if self.unfreeze_last_n_layers and index >= self.num_groups - self.unfreeze_last_n_layers:
                trainable = True
            for parameter in module.parameters():
                parameter.requires_grad_(trainable)
        merge_trainable = self.freeze_ratio < 1.0 or self.unfreeze_last_n_layers > 0
        for parameter in self.merge.parameters():
            parameter.requires_grad_(merge_trainable)
        if self.group_prompt is not None:
            self.group_prompt.requires_grad_(True)
        for module in (self.adapter_down, self.adapter_up, self.interaction, self.interaction_out):
            if module is not None:
                for parameter in module.parameters():
                    parameter.requires_grad_(True)
        self.fuse.requires_grad_(True)

    def freeze_audit(self):
        trainable = [name for name, parameter in self.named_parameters() if parameter.requires_grad]
        total = sum(parameter.numel() for parameter in self.parameters())
        active = sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
        return {'trainable_names': trainable, 'trainable': active, 'total': total,
                'ratio': active / max(1, total)}

    def _groups(self, hsi: torch.Tensor) -> torch.Tensor:
        if hsi.ndim != 4:
            raise ValueError(f'Expected HSI image (B,C,H,W), got {tuple(hsi.shape)}')
        if hsi.shape[1] < self.num_groups:
            raise ValueError(f'HSI channels {hsi.shape[1]} < num_groups {self.num_groups}')
        # The sampler intentionally expands one loader item to the configured
        # internal batch (32 in the DaSSP HOT protocol).  Keeping four full
        # 256x256 feature maps for every expanded item makes this optional
        # prior dominate peak memory.  Its output is pooled to the ViPT token
        # grid immediately afterwards, so a bounded internal raster preserves
        # the adapter contract while avoiding an otherwise unnecessary OOM.
        if max(int(hsi.shape[-2]), int(hsi.shape[-1])) > 64:
            hsi = F.adaptive_avg_pool2d(hsi, (64, 64))
        chunks = torch.tensor_split(hsi, self.num_groups, dim=1)
        feats = []
        for index, (chunk, proj) in enumerate(zip(chunks, self.group_proj)):
            if self.training and self.group_drop > 0:
                keep = (torch.rand(chunk.shape[0], 1, 1, 1, device=chunk.device)
                        >= self.group_drop).to(chunk.dtype)
                chunk = chunk * keep
            feature = proj(chunk.mean(dim=1, keepdim=True))
            if self.group_prompt is not None:
                feature = feature + self.group_prompt[:, index].to(feature.dtype)
            feats.append(feature)
        merged = self.merge(torch.cat(feats, dim=1))
        if self.adapter_down is not None:
            merged = merged + self.adapter_up(F.gelu(self.adapter_down(merged)))
        return merged

    def forward(self, hsi: torch.Tensor, target_tokens: int,
                grid_size: Optional[tuple] = None) -> torch.Tensor:
        feature = self._groups(hsi)
        if grid_size is None:
            side = int(target_tokens ** 0.5)
            grid_size = (side, side)
        feature = F.adaptive_avg_pool2d(feature, grid_size)
        tokens = feature.flatten(2).transpose(1, 2)
        if tokens.shape[1] != target_tokens:
            tokens = F.interpolate(tokens.transpose(1, 2), size=target_tokens,
                                   mode='linear', align_corners=False).transpose(1, 2)
        if self.interaction is not None:
            interaction, _ = self.interaction(tokens, tokens, tokens, need_weights=False)
            tokens = tokens + self.interaction_out(interaction)
        return self.fuse * tokens


class PrevSearchTokenFusion(nn.Module):
    def __init__(self, dim: int, detach: bool = True, conf_gate: bool = True,
                 fuse_init: float = 0.0, token_drop: float = 0.0):
        super().__init__()
        self.dim = int(dim)
        self.detach = bool(detach)
        self.conf_gate = bool(conf_gate)
        self.token_drop = float(token_drop)
        self.norm = nn.LayerNorm(dim)
        self.align = nn.Linear(dim, dim, bias=False)
        self.fuse = nn.Parameter(torch.tensor(float(fuse_init)))
        self.gate = nn.Linear(dim, 1) if conf_gate else None
        if self.gate is not None:
            nn.init.zeros_(self.gate.weight)
            nn.init.constant_(self.gate.bias, -4.0)
        self._prev: Optional[torch.Tensor] = None

    def reset_temporal_state(self):
        self._prev = None

    def forward(self, tokens: torch.Tensor, prev_search_tokens: Optional[torch.Tensor] = None,
                confidence: Optional[torch.Tensor] = None, update: bool = True):
        if tokens.ndim != 3 or tokens.shape[-1] != self.dim:
            raise ValueError(f'Expected (B,N,{self.dim}), got {tuple(tokens.shape)}')
        prev = prev_search_tokens if prev_search_tokens is not None else (
            self._prev if not self.training else None)
        if prev is None:
            fused = tokens
        else:
            if prev.shape != tokens.shape:
                raise ValueError(f'Previous token shape {tuple(prev.shape)} != {tuple(tokens.shape)}')
            if self.training and self.token_drop > 0:
                keep = (torch.rand(tokens.shape[0], 1, 1, device=tokens.device)
                        >= self.token_drop).to(tokens.dtype)
                prev = prev * keep
            prev = prev.detach() if self.detach else prev
            aligned = self.align(self.norm(prev))
            gate = self.gate(tokens.mean(1)).sigmoid().view(-1, 1, 1) if self.gate is not None else 1.0
            if confidence is not None:
                gate = gate * confidence.reshape(-1, 1, 1).to(tokens.dtype).clamp(0, 1)
            fused = tokens + self.fuse * gate * aligned
        if update and not self.training:
            self._prev = tokens.detach() if self.detach else tokens
        return fused


class TemporalTokenInteractor(nn.Module):
    """Gated recurrent token bridge used after the frozen backbone.

    This is intentionally a small, protocol-neutral state slot rather than a
    replacement HiViT block.  It accepts explicit previous tokens for a
    caller-controlled sequence, otherwise uses its evaluation cache.  The
    cache is updated only after the current frame has been computed and is
    detached by default, so inference cannot grow an autograd graph across
    frames.  ``layer_indices`` is metadata for callers that want to associate
    this bridge with selected backbone stages; the current DaSSP token API
    exposes one post-backbone feature, so an empty list means the final stage.
    """
    def __init__(self, dim: int, depth: int = 2, layer_indices=(),
                 detach: bool = True, conf_gate: bool = True,
                 fuse_init: float = 0.0, token_drop: float = 0.0,
                 anchor_fuse: float = 0.1):
        super().__init__()
        self.dim = int(dim)
        self.depth = max(1, int(depth))
        self.layer_indices = tuple(int(i) for i in layer_indices)
        self.detach = bool(detach)
        self.conf_gate = bool(conf_gate)
        self.token_drop = float(token_drop)
        self.anchor_fuse = float(anchor_fuse)
        self.norm = nn.LayerNorm(dim)
        self.align = nn.Linear(dim, dim, bias=False)
        self.anchor_proj = nn.Linear(dim, dim, bias=False)
        self.fuse = nn.Parameter(torch.tensor(float(fuse_init)))
        self.gate = nn.Linear(dim, 1) if conf_gate else None
        if self.gate is not None:
            nn.init.zeros_(self.gate.weight)
            nn.init.constant_(self.gate.bias, -4.0)
        self._temporal_tokens: Optional[torch.Tensor] = None

    @property
    def temporal_tokens(self) -> Optional[torch.Tensor]:
        return self._temporal_tokens

    def reset_temporal_state(self):
        self._temporal_tokens = None

    def _confidence_gate(self, tokens: torch.Tensor,
                         confidence: Optional[torch.Tensor]) -> torch.Tensor:
        if self.gate is None:
            gate = tokens.new_ones(tokens.shape[0], 1, 1)
        else:
            gate = self.gate(tokens.mean(1)).sigmoid().view(-1, 1, 1)
        if confidence is not None:
            gate = gate * confidence.reshape(-1, 1, 1).to(tokens.dtype).clamp(0, 1)
        return gate

    def forward(self, tokens: torch.Tensor,
                temporal_tokens: Optional[torch.Tensor] = None,
                anchor_tokens: Optional[torch.Tensor] = None,
                confidence: Optional[torch.Tensor] = None,
                layer_index: Optional[int] = None, update: bool = True):
        if tokens.ndim != 3 or tokens.shape[-1] != self.dim:
            raise ValueError(f'Expected (B,N,{self.dim}), got {tuple(tokens.shape)}')
        if self.layer_indices and layer_index is not None and int(layer_index) not in self.layer_indices:
            return tokens
        previous = temporal_tokens if temporal_tokens is not None else (
            self._temporal_tokens if not self.training else None)
        gate = self._confidence_gate(tokens, confidence)
        if previous is not None:
            if previous.shape != tokens.shape:
                raise ValueError(f'Temporal token shape {tuple(previous.shape)} != {tuple(tokens.shape)}')
            if self.training and self.token_drop > 0:
                keep = (torch.rand(tokens.shape[0], 1, 1, device=tokens.device)
                        >= self.token_drop).to(tokens.dtype)
                previous = previous * keep
            previous = previous.detach() if self.detach else previous
            fused = tokens + self.fuse * gate * self.align(self.norm(previous))
        else:
            fused = tokens

        # Template anchoring is used only for writing the next state.  It
        # prevents a low-confidence frame from replacing the state with an
        # unbounded drift while keeping the disabled/zero-gated path exact.
        state_candidate = tokens
        if anchor_tokens is not None:
            if anchor_tokens.ndim != 3 or anchor_tokens.shape[0] != tokens.shape[0]:
                raise ValueError('anchor_tokens must be (B,N,C) with matching batch size')
            anchor = self.anchor_proj(self.norm(anchor_tokens.mean(1, keepdim=True)))
            state_candidate = state_candidate + self.anchor_fuse * anchor
        if previous is None:
            new_state = state_candidate
        else:
            new_state = previous + gate * (state_candidate - previous)
        if update and not self.training:
            self._temporal_tokens = new_state.detach() if self.detach else new_state
        return fused
