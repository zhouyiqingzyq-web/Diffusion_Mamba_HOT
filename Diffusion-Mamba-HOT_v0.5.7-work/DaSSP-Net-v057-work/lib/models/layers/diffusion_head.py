"""Score-map diffusion refiner with optional strong SST conditioning."""
from __future__ import annotations

from typing import Optional
import torch
from torch import nn
import torch.nn.functional as F


class ConditionalDiffusionScoreRefiner(nn.Module):
    def __init__(self, feat_channels: int, num_steps: int = 1000,
                 ddim_steps: int = 2, early_exit_step: int = 0,
                 beta_schedule: str = "linear", prev_dropout: float = 0.1,
                 use_film_cond: bool = False, cfg_drop_prob: float = 0.0,
                 cfg_scale: float = 1.0, use_spec_temp_guide: bool = False):
        super().__init__()
        if beta_schedule not in ("linear", "cosine"):
            raise ValueError(f"Unsupported beta schedule: {beta_schedule}")
        self.feat_channels = int(feat_channels)
        self.num_steps = int(num_steps)
        self.ddim_steps = int(ddim_steps)
        self.early_exit_step = int(early_exit_step)
        self.prev_dropout = float(prev_dropout)
        self.use_film_cond = bool(use_film_cond)
        self.cfg_drop_prob = float(cfg_drop_prob)
        self.cfg_scale = float(cfg_scale)
        self.use_spec_temp_guide = bool(use_spec_temp_guide)
        if not 0 <= self.cfg_drop_prob <= 1:
            raise ValueError("cfg_drop_prob must be in [0, 1]")
        if self.cfg_scale < 0:
            raise ValueError("cfg_scale must be non-negative")
        if beta_schedule == "cosine":
            t = torch.linspace(0, 1, self.num_steps + 1)
            alpha = torch.cos((t + 0.008) / 1.008 * torch.pi / 2).square()
            betas = (1 - alpha[1:] / alpha[:-1]).clamp(1e-5, 0.999)
        else:
            betas = torch.linspace(1e-4, 2e-2, self.num_steps)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumprod", torch.cumprod(1 - betas, dim=0))
        self.cond_proj = nn.Conv2d(self.feat_channels, 16, 1)
        self.prev_proj = nn.Conv2d(1, 16, 1)
        self.base_proj = nn.Conv2d(1, 1, 1)
        self.spec_proj = nn.Conv2d(self.feat_channels, 16, 1)
        self.spec_token_proj = nn.Linear(self.feat_channels, 16)
        self.temporal_proj = nn.Linear(self.feat_channels, 16)
        self.time_proj = nn.Sequential(nn.Linear(16, 16), nn.SiLU(), nn.Linear(16, 16))
        self.predict_in = nn.Conv2d(1 + 16 + 16 + 1, 32, 3, padding=1)
        self.predict_out = nn.Conv2d(32, 1, 1)
        self.film = nn.Linear(16 * 3, 64)
        self.guide_proj = nn.Conv2d(16, 1, 1)
        nn.init.zeros_(self.guide_proj.weight)
        nn.init.zeros_(self.guide_proj.bias)
        self.beta_fuse = nn.Parameter(torch.zeros(1))

    def _time_embedding(self, t: torch.Tensor, channels: int = 16) -> torch.Tensor:
        half = channels // 2
        freq = torch.exp(torch.arange(half, device=t.device, dtype=torch.float32) *
                         (-torch.log(torch.tensor(10000.0, device=t.device)) /
                          max(half - 1, 1)))
        phase = t.float().unsqueeze(1) * freq.unsqueeze(0)
        return self.time_proj(torch.cat((phase.sin(), phase.cos()), dim=1))

    def _condition_vector(self, condition: Optional[torch.Tensor], batch: int,
                          device, dtype, kind: str) -> torch.Tensor:
        if condition is None:
            return torch.zeros(batch, 16, device=device, dtype=dtype)
        if condition.ndim == 4:
            pooled = condition.mean(dim=(-2, -1))
        elif condition.ndim == 3:
            pooled = condition.mean(dim=1)
        elif condition.ndim == 2:
            pooled = condition
        else:
            raise ValueError(f"Unsupported {kind} condition shape: {tuple(condition.shape)}")
        if pooled.shape[0] != batch or pooled.shape[-1] != self.feat_channels:
            raise ValueError(f"{kind} condition must end in {self.feat_channels} channels, got {tuple(pooled.shape)}")
        projection = self.spec_token_proj if kind == "spectral" else self.temporal_proj
        return projection(pooled.to(dtype))

    def _spatial_spectral(self, spectral_condition: Optional[torch.Tensor], feat_2d: torch.Tensor) -> torch.Tensor:
        if spectral_condition is None:
            return torch.zeros(feat_2d.shape[0], 16, feat_2d.shape[-2], feat_2d.shape[-1],
                               device=feat_2d.device, dtype=feat_2d.dtype)
        if spectral_condition.ndim == 4:
            if spectral_condition.shape[1] != self.feat_channels:
                raise ValueError("4D spectral condition must have feat_channels channels")
            return self.spec_proj(F.interpolate(spectral_condition.to(feat_2d.dtype),
                                                size=feat_2d.shape[-2:], mode="bilinear",
                                                align_corners=False))
        vector = self._condition_vector(spectral_condition, feat_2d.shape[0],
                                        feat_2d.device, feat_2d.dtype, "spectral")
        return vector[:, :, None, None].expand(-1, -1, feat_2d.shape[-2], feat_2d.shape[-1])

    def _predict(self, feat_2d, x_t, t, base_score_map, prev_score_map=None,
                 spectral_condition=None, temporal_condition=None,
                 cond_drop_mask=None, force_uncond: bool = False):
        batch = x_t.shape[0]
        spatial = self.cond_proj(feat_2d)
        spectral_map = self._spatial_spectral(spectral_condition, feat_2d)
        spectral_vec = self._condition_vector(spectral_condition, batch, x_t.device, x_t.dtype, "spectral")
        temporal_vec = self._condition_vector(temporal_condition, batch, x_t.device, x_t.dtype, "temporal")
        temb = self._time_embedding(t, spatial.shape[1]).to(x_t.dtype)
        spatial = spatial + temb.unsqueeze(-1).unsqueeze(-1)
        previous = torch.zeros_like(spatial) if prev_score_map is None else self.prev_proj(prev_score_map.to(x_t.dtype))
        base = self.base_proj(base_score_map.to(x_t.dtype))
        if force_uncond:
            spatial = torch.zeros_like(spatial)
            spectral_map = torch.zeros_like(spectral_map)
            spectral_vec = torch.zeros_like(spectral_vec)
            temporal_vec = torch.zeros_like(temporal_vec)
            previous = torch.zeros_like(previous)
            base = torch.zeros_like(base)
        elif cond_drop_mask is not None:
            keep = (~cond_drop_mask).to(x_t.dtype).view(batch, 1, 1, 1)
            spatial = spatial * keep
            spectral_map = spectral_map * keep
            spectral_vec = spectral_vec * keep.view(batch, 1)
            temporal_vec = temporal_vec * keep.view(batch, 1)
            previous = previous * keep
            base = base * keep
        h = self.predict_in(torch.cat((x_t, spatial, previous, base), dim=1))
        if self.use_film_cond:
            film = self.film(torch.cat((spatial.mean((-2, -1)), spectral_vec, temporal_vec), dim=1))
            scale, shift = film.chunk(2, dim=1)
            h = h * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = F.silu(h)
        return self.predict_out(h).sigmoid(), spectral_map

    def forward_train(self, feat_2d: torch.Tensor, base_score_map: torch.Tensor,
                      gt_score_map: torch.Tensor, prev_score_map: Optional[torch.Tensor] = None,
                      spectral_condition: Optional[torch.Tensor] = None,
                      temporal_condition: Optional[torch.Tensor] = None):
        if gt_score_map.shape != base_score_map.shape:
            raise ValueError("base_score_map and gt_score_map must have the same shape")
        batch = gt_score_map.shape[0]
        t = torch.randint(0, self.num_steps, (batch,), device=gt_score_map.device)
        a = self.alphas_cumprod[t].view(batch, 1, 1, 1)
        noise = torch.randn_like(gt_score_map)
        x_t = a.sqrt() * gt_score_map + (1 - a).sqrt() * noise
        if prev_score_map is not None and self.training and self.prev_dropout:
            keep = torch.rand(batch, 1, 1, 1, device=gt_score_map.device) >= self.prev_dropout
            prev_score_map = prev_score_map * keep
        drop = (torch.rand(batch, device=gt_score_map.device) < self.cfg_drop_prob
                if self.training and self.cfg_drop_prob else None)
        pred_x0, spectral_map = self._predict(feat_2d, x_t, t, base_score_map,
                                              prev_score_map, spectral_condition,
                                              temporal_condition, cond_drop_mask=drop)
        loss_diff = F.mse_loss(pred_x0, gt_score_map)
        refined = (base_score_map + self.beta_fuse * (pred_x0 - base_score_map)).clamp(0, 1)
        return {"score_map_ctr": refined, "loss_diff": loss_diff, "pred_x0": pred_x0,
                "spectral_condition_map": spectral_map}

    @torch.no_grad()
    def ddim_refine(self, feat_2d: torch.Tensor, base_score_map: torch.Tensor,
                    prev_score_map: Optional[torch.Tensor] = None,
                    spectral_condition: Optional[torch.Tensor] = None,
                    temporal_condition: Optional[torch.Tensor] = None,
                    ddim_steps: Optional[int] = None, early_exit_step: Optional[int] = None):
        steps = int(self.ddim_steps if ddim_steps is None else ddim_steps)
        if steps < 1:
            raise ValueError("ddim_steps must be >= 1")
        exit_step = self.early_exit_step if early_exit_step is None else int(early_exit_step)
        x = base_score_map
        indices = torch.linspace(self.num_steps - 1, 0, steps, device=x.device).long()
        if exit_step > 0:
            indices = indices[:min(exit_step, len(indices))]
        spectral_map = torch.zeros(x.shape[0], 16, x.shape[-2], x.shape[-1], device=x.device, dtype=x.dtype)
        for index, idx in enumerate(indices):
            t = torch.full((x.shape[0],), int(idx), device=x.device, dtype=torch.long)
            cond, spectral_map = self._predict(feat_2d, x, t, base_score_map, prev_score_map,
                                               spectral_condition, temporal_condition)
            if self.cfg_scale != 1.0:
                uncond, _ = self._predict(feat_2d, x, t, base_score_map, prev_score_map,
                                          spectral_condition, temporal_condition, force_uncond=True)
                pred = uncond + self.cfg_scale * (cond - uncond)
            else:
                pred = cond
            if index + 1 == len(indices):
                x = pred
            else:
                a_t = self.alphas_cumprod[idx]
                a_prev = self.alphas_cumprod[indices[index + 1]]
                eps = (x - a_t.sqrt() * pred) / (1 - a_t).sqrt().clamp_min(1e-6)
                x = a_prev.sqrt() * pred + (1 - a_prev).sqrt() * eps
        if self.use_spec_temp_guide:
            x = x + 0.1 * torch.tanh(self.guide_proj(spectral_map))
        refined = (base_score_map + self.beta_fuse * (x - base_score_map)).clamp(0, 1)
        return refined

    def forward(self, feat_2d, base_score_map, gt_score_map=None, prev_score_map=None,
                ddim_steps=None, spectral_condition=None, temporal_condition=None,
                mem_state=None):
        temporal_condition = temporal_condition if temporal_condition is not None else mem_state
        if self.training and gt_score_map is not None:
            return self.forward_train(feat_2d, base_score_map, gt_score_map, prev_score_map,
                                      spectral_condition, temporal_condition)
        return {"score_map_ctr": self.ddim_refine(feat_2d, base_score_map, prev_score_map,
                                                   spectral_condition, temporal_condition,
                                                   ddim_steps)}
