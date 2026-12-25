"""Zero-gated Transformer/Mamba mixture adapter without domain labels."""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F
from .cs_mamba import CrossSpectralMambaBlock


class _AttentionExpert(nn.Module):
    def __init__(self, dim: int, heads: int = 4):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        h = self.norm(x)
        h, _ = self.attn(h, h, h, need_weights=False)
        return self.proj(h)


class HybridMoETMAdapter(nn.Module):
    def __init__(self, dim: int, num_experts: int = 3, top_k: int = 1,
                 mamba_d_state: int = 16, lb_loss_weight: float = 0.01):
        super().__init__()
        self.dim = int(dim)
        self.num_experts = int(num_experts)
        self.top_k = max(1, min(int(top_k), self.num_experts))
        self.lb_loss_weight = float(lb_loss_weight)
        heads = 4 if dim % 4 == 0 else 1
        self.router = nn.Linear(dim, self.num_experts)
        self.experts = nn.ModuleList([
            _AttentionExpert(dim, heads),
            nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim)),
            CrossSpectralMambaBlock(dim, mamba_d_state, 'bidir')
        ] + [_AttentionExpert(dim, heads) for _ in range(max(0, self.num_experts - 3))])
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        if x.ndim != 3 or x.shape[-1] != self.dim:
            raise ValueError(f'Expected (B,N,{self.dim}), got {tuple(x.shape)}')
        logits = self.router(x.mean(dim=1))
        weights = logits.softmax(-1)
        topv, topi = torch.topk(weights, self.top_k, dim=-1)
        topv = topv / topv.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        result = torch.zeros_like(x)
        for expert_idx, expert in enumerate(self.experts):
            selected = (topi == expert_idx)
            coeff = (topv * selected.to(topv.dtype)).sum(dim=-1).view(-1, 1, 1)
            result = result + coeff * expert(x)
        importance = weights.mean(0)
        load = (topi.unsqueeze(-1) == torch.arange(self.num_experts, device=x.device).view(1, 1, -1)).any(1).float().mean(0)
        loss_lb = self.lb_loss_weight * self.num_experts * (importance * load).sum()
        out = x + self.alpha * result
        if return_aux:
            return out, {'loss_moe_lb': loss_lb, 'router_weights': weights.detach()}
        return out
