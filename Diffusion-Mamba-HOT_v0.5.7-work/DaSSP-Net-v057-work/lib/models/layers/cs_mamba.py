"""Cross spectral/spatial state-space adapter.

The adapter is intentionally residual and zero gated.  It can therefore be
added to a pretrained ViPT backbone without changing the initial function.
``mamba_ssm`` is optional; the depthwise bidirectional convolution is a
deterministic CPU/CUDA fallback used when its CUDA extension is unavailable.
"""
from __future__ import annotations

from typing import Optional, Tuple
import torch
from torch import nn
import torch.nn.functional as F

try:  # importing mamba_ssm can fail when its CUDA extension is absent
    from mamba_ssm import Mamba as _Mamba
except Exception:  # pragma: no cover - depends on the host installation
    _Mamba = None


class CrossSpectralMambaBlock(nn.Module):
    def __init__(self, dim: int, d_state: int = 16, scan_mode: str = "bidir"):
        super().__init__()
        if scan_mode not in ("bidir", "dual_axis"):
            raise ValueError(f"Unsupported scan mode: {scan_mode}")
        self.dim = int(dim)
        self.scan_mode = scan_mode
        self.norm = nn.LayerNorm(dim)
        self.mamba = None
        self._mamba_failed = False
        if _Mamba is not None:
            try:
                self.mamba = _Mamba(d_model=dim, d_state=d_state, d_conv=4, expand=1)
            except Exception:
                self.mamba = None
        # Groups=dim keeps the fallback light and preserves channel identity.
        self.forward_conv = nn.Conv1d(dim, dim, 3, padding=1, groups=dim, bias=False)
        self.backward_conv = nn.Conv1d(dim, dim, 3, padding=1, groups=dim, bias=False)
        self.mix = nn.Linear(dim, dim)
        nn.init.zeros_(self.mix.weight)
        nn.init.zeros_(self.mix.bias)

    def _scan(self, x: torch.Tensor) -> torch.Tensor:
        if self.mamba is not None and x.is_cuda and not self._mamba_failed:
            try:
                return self.mamba(x)
            except (RuntimeError, ImportError):
                # A CPU-only build may import successfully but fail at call.
                self._mamba_failed = True
        y = x.transpose(1, 2)
        fwd = self.forward_conv(y)
        rev = torch.flip(self.backward_conv(torch.flip(y, dims=(-1,))), dims=(-1,))
        return ((fwd + rev) * 0.5).transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[-1] != self.dim:
            raise ValueError(f"Expected (B,N,{self.dim}), got {tuple(x.shape)}")
        h = self._scan(self.norm(x))
        # The projected branch starts at zero, while the raw scan gives the
        # outer zero-initialized alpha a nonzero gradient on step one.
        return x + h + self.mix(h)


class CrossSpectralMambaAdapter(nn.Module):
    """Stacked zero-gated blocks with an optional detached temporal state."""
    def __init__(self, dim: int, depth: int = 2, d_state: int = 16,
                 scan_mode: str = "bidir", use_temporal_state: bool = False):
        super().__init__()
        self.dim = int(dim)
        self.use_temporal_state = bool(use_temporal_state)
        self.blocks = nn.ModuleList([CrossSpectralMambaBlock(dim, d_state, scan_mode)
                                     for _ in range(int(depth))])
        self.alpha = nn.Parameter(torch.zeros(1))
        self.temporal_gate = nn.Linear(dim, 1) if self.use_temporal_state else None
        if self.temporal_gate is not None:
            nn.init.zeros_(self.temporal_gate.weight)
            nn.init.constant_(self.temporal_gate.bias, -4.0)
        # ``_temporal_tokens`` is the public semantic name used by the
        # backbone integration.  Keep ``_mem_state`` as an alias for older
        # callers/checkpoints instead of changing the forward API.
        self._temporal_tokens: Optional[torch.Tensor] = None
        self._mem_state: Optional[torch.Tensor] = None

    def reset_temporal_state(self) -> None:
        self._temporal_tokens = None
        self._mem_state = None

    @property
    def temporal_tokens(self) -> Optional[torch.Tensor]:
        return self._temporal_tokens

    def forward(self, x: torch.Tensor, mem_state: Optional[torch.Tensor] = None,
                confidence: Optional[torch.Tensor] = None,
                return_state: bool = False, detach_state: bool = False):
        if x.ndim != 3 or x.shape[-1] != self.dim:
            raise ValueError(f"Expected (B,N,{self.dim}), got {tuple(x.shape)}")
        h = x
        # A caller supplied state has precedence.  The internal cache is only
        # used during evaluation so independent training batches never leak
        # state into one another.
        state = mem_state if mem_state is not None else (
            self._temporal_tokens if not self.training else None)
        for block in self.blocks:
            h = block(h)
            # Apply the previous-frame token at every block.  This keeps the
            # interaction continuous across the stack while retaining the
            # zero-gated outer residual for exact disabled-equivalence.
            if self.use_temporal_state and state is not None:
                if state.shape != h.shape:
                    raise ValueError(
                        f"mem_state shape {tuple(state.shape)} != {tuple(h.shape)}")
                pooled = h.mean(dim=1)
                gate = torch.sigmoid(self.temporal_gate(pooled)).view(-1, 1, 1)
                if confidence is not None:
                    gate = gate * confidence.reshape(-1, 1, 1).to(gate.dtype).clamp(0, 1)
                h = h + gate * (state - h)
        new_state = h.detach() if detach_state else h
        if self.use_temporal_state and not self.training:
            self._temporal_tokens = new_state
            self._mem_state = new_state
        out = x + self.alpha * (h - x)
        return (out, new_state) if return_state else out
