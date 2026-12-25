"""Optional glue for CS-Mamba and score-map diffusion."""
from __future__ import annotations
from typing import Optional
from torch import nn
from lib.models.layers.cs_mamba import CrossSpectralMambaAdapter
from lib.models.layers.diffusion_head import ConditionalDiffusionScoreRefiner
from lib.models.layers.hivit_prev_fusion import (
    BandGroupedHiViTAdapter, PrevSearchTokenFusion, TemporalTokenInteractor)
from lib.models.layers.moe_tm_adapter import HybridMoETMAdapter


class DMHotWrapper(nn.Module):
    def __init__(self, dim: int, mamba_cfg=None, diffusion_cfg=None,
                 hivit_cfg=None, prev_cfg=None, hybrid_cfg=None, anti_cfg=None,
                 temporal_interact_cfg=None):
        super().__init__()
        mamba_cfg = mamba_cfg or {}
        diffusion_cfg = diffusion_cfg or {}
        hivit_cfg = hivit_cfg or {}
        prev_cfg = prev_cfg or {}
        temporal_interact_cfg = temporal_interact_cfg or {}
        hybrid_cfg = hybrid_cfg or {}
        anti_cfg = anti_cfg or {}
        self.mamba = CrossSpectralMambaAdapter(
            dim, mamba_cfg.get('DEPTH', 2), mamba_cfg.get('D_STATE', 16),
            mamba_cfg.get('SCAN_MODE', 'bidir'), mamba_cfg.get('USE_TEMPORAL_STATE', False)
        ) if mamba_cfg.get('ENABLE', False) else None
        self.diffusion = ConditionalDiffusionScoreRefiner(
            dim, diffusion_cfg.get('NUM_STEPS', 1000), diffusion_cfg.get('DDIM_STEPS', 2),
            diffusion_cfg.get('EARLY_EXIT_STEP', 0), diffusion_cfg.get('BETA_SCHEDULE', 'linear'),
            anti_cfg.get('PREV_MAP_DROP', 0.2),
            diffusion_cfg.get('USE_FILM_COND', False),
            diffusion_cfg.get('CFG_DROP_PROB', 0.0),
            diffusion_cfg.get('CFG_SCALE', 1.0),
            diffusion_cfg.get('USE_SPEC_TEMP_GUIDE', False)
        ) if diffusion_cfg.get('ENABLE', False) else None
        self.hivit_prior = BandGroupedHiViTAdapter(
            dim, hivit_cfg.get('NUM_GROUPS', 4), hivit_cfg.get('CKPT_PATH', ''),
            hivit_cfg.get('FREEZE', True), hivit_cfg.get('FUSE_INIT', 0.0),
            anti_cfg.get('BAND_GROUP_DROP', 0.0),
            hivit_cfg.get('FREEZE_RATIO', 1.0),
            hivit_cfg.get('UNFREEZE_LAST_N_LAYERS', 0),
            hivit_cfg.get('PROMPT_ENABLE', True),
            hivit_cfg.get('ADAPTER_ENABLE', True),
            hivit_cfg.get('INTERACTION_ENABLE', True),
            hivit_cfg.get('ADAPTER_DIM', 32),
            hivit_cfg.get('INTERACTION_HEADS', 4),
        ) if hivit_cfg.get('ENABLE', False) else None
        self.prev_search = PrevSearchTokenFusion(
            dim, prev_cfg.get('DETACH', True), prev_cfg.get('CONF_GATE', True),
            prev_cfg.get('FUSE_INIT', 0.0), anti_cfg.get('PREV_TOKEN_DROP', 0.0)
        ) if prev_cfg.get('ENABLE', False) else None
        layer_indices = temporal_interact_cfg.get('LAYER_INDICES', ())
        if isinstance(layer_indices, str):
            layer_indices = tuple(int(item) for item in layer_indices.split(',') if item.strip())
        self.temporal_interact = TemporalTokenInteractor(
            dim,
            temporal_interact_cfg.get('DEPTH', 2),
            layer_indices,
            temporal_interact_cfg.get('DETACH', True),
            temporal_interact_cfg.get('CONF_GATE', True),
            temporal_interact_cfg.get('FUSE_INIT', 0.0),
            anti_cfg.get('PREV_TOKEN_DROP', 0.2),
            temporal_interact_cfg.get('ANCHOR_FUSE', 0.1),
        ) if temporal_interact_cfg.get('ENABLE', False) else None
        self.hybrid = HybridMoETMAdapter(
            dim, hybrid_cfg.get('NUM_EXPERTS', 3), hybrid_cfg.get('TOP_K', 1),
            hybrid_cfg.get('MAMBA_D_STATE', 16), hybrid_cfg.get('LB_LOSS_WEIGHT', 0.01)
        ) if hybrid_cfg.get('ENABLE', False) else None

    def enhance_tokens(self, tokens, **kwargs):
        return self.mamba(tokens, **kwargs) if self.mamba is not None else tokens

    def refine_score_map(self, feat_2d, base_score_map, gt_score_map=None,
                         prev_score_map=None, ddim_steps=None,
                         spectral_condition=None, temporal_condition=None,
                         mem_state=None):
        if self.diffusion is None:
            return {'score_map_ctr': base_score_map}
        return self.diffusion(feat_2d, base_score_map, gt_score_map, prev_score_map,
                              ddim_steps, spectral_condition, temporal_condition, mem_state)

    def reset_temporal_state(self):
        if self.mamba is not None:
            self.mamba.reset_temporal_state()
        if self.prev_search is not None:
            self.prev_search.reset_temporal_state()
        if self.temporal_interact is not None:
            self.temporal_interact.reset_temporal_state()

    def enhance_backbone_tokens(self, tokens, hsi=None, prev_search_tokens=None,
                                confidence=None, anchor_tokens=None,
                                temporal_tokens=None, layer_index=None):
        aux = {}
        if self.hivit_prior is not None and hsi is not None:
            prior = self.hivit_prior(hsi, tokens.shape[1], (int(tokens.shape[1] ** .5),
                                                             int(tokens.shape[1] ** .5)))
            tokens = tokens + prior
            aux['feat_spec'] = prior
        if self.prev_search is not None:
            tokens = self.prev_search(tokens, prev_search_tokens, confidence)
        if self.temporal_interact is not None:
            tokens = self.temporal_interact(
                tokens,
                temporal_tokens=temporal_tokens if temporal_tokens is not None
                else prev_search_tokens,
                anchor_tokens=anchor_tokens,
                confidence=confidence,
                layer_index=layer_index,
            )
        if self.hybrid is not None:
            tokens, hybrid_aux = self.hybrid(tokens, return_aux=True)
            aux.update(hybrid_aux)
        if self.mamba is not None:
            tokens, mem_state = self.mamba(
                tokens, mem_state=temporal_tokens, return_state=True, detach_state=True)
            aux['feat_sst'] = tokens
            aux['mem_state'] = mem_state
            aux['temporal_tokens'] = mem_state
        # Explicit write-back candidate for the actor's t -> t+1 loop.
        aux['next_search_tokens'] = tokens
        return tokens, aux

    def forward(self, tokens, **kwargs):
        return self.enhance_tokens(tokens, **kwargs)
