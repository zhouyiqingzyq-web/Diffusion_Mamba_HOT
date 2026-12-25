"""Low-cost checks for the optional v0.5.7 modules.

This script uses synthetic tensors only; it does not claim dataset or OPE
coverage.  It is intended to run before a real training launch.
"""
import sys
import tempfile
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lib.models.layers.cs_mamba import CrossSpectralMambaAdapter
from lib.models.layers.diffusion_head import ConditionalDiffusionScoreRefiner
from lib.models.vipt.dm_hot_wrapper import DMHotWrapper
from lib.models.layers.hivit_prev_fusion import (
    BandGroupedHiViTAdapter, PrevSearchTokenFusion, TemporalTokenInteractor)
from lib.models.layers.moe_tm_adapter import HybridMoETMAdapter
from lib.train.trainers.ltr_trainer import ModelEMA


def main():
    torch.manual_seed(7)
    x = torch.randn(2, 12, 32, requires_grad=True)
    adapter = CrossSpectralMambaAdapter(32, depth=2, use_temporal_state=True)
    y, state = adapter(x, return_state=True, detach_state=False)
    assert y.shape == x.shape and state.shape == x.shape
    y.mean().backward()
    assert any(p.grad is not None for p in adapter.parameters() if p.requires_grad)
    adapter.reset_temporal_state()
    y2, state2 = adapter(x.detach(), return_state=True, detach_state=True)
    assert y2.shape == x.shape and not state2.requires_grad
    # Evaluation cache is populated only after a real frame and reset must
    # remove both the compatibility alias and the public temporal token name.
    adapter.eval()
    adapter(x.detach())
    assert adapter.temporal_tokens is not None
    adapter.reset_temporal_state()
    assert adapter.temporal_tokens is None

    feat = torch.randn(2, 32, 16, 16, requires_grad=True)
    base = torch.sigmoid(torch.randn(2, 1, 16, 16, requires_grad=True))
    gt = torch.sigmoid(torch.randn(2, 1, 16, 16))
    refiner = ConditionalDiffusionScoreRefiner(
        32, num_steps=32, ddim_steps=2, use_film_cond=True,
        cfg_drop_prob=0.2, cfg_scale=1.5, use_spec_temp_guide=True)
    refiner.train()
    spectral = torch.randn(2, 16, 32)
    temporal = torch.randn(2, 16, 32)
    train_out = refiner.forward_train(feat, base, gt, base.detach(), spectral, temporal)
    assert train_out['score_map_ctr'].shape == base.shape
    train_out['loss_diff'].backward()
    assert feat.grad is not None
    refiner.eval()
    for steps in (1, 2, 3):
        out = refiner.ddim_refine(feat.detach(), base.detach(), base.detach(),
                                  spectral, temporal, ddim_steps=steps)
        assert out.shape == base.shape and torch.isfinite(out).all()

    # Explicit T=3 state write-back/reset simulation.  The production actor
    # detaches these values between frames; this check catches shape drift.
    temporal.reset_temporal_state() if hasattr(temporal, 'reset_temporal_state') else None
    recurrent = TemporalTokenInteractor(32, depth=2, fuse_init=1e-3)
    recurrent.eval()
    state = None
    for index in range(3):
        frame = recurrent(x.detach() + index * 0.1, temporal_tokens=state,
                          anchor_tokens=x.detach())
        state = recurrent.temporal_tokens
        assert frame.shape == x.shape and state is not None and not state.requires_grad
    recurrent.reset_temporal_state()
    assert recurrent.temporal_tokens is None

    disabled = DMHotWrapper(32, {'ENABLE': False}, {'ENABLE': False})
    assert torch.equal(disabled.enhance_tokens(x.detach()), x.detach())
    assert torch.equal(disabled.refine_score_map(feat.detach(), base.detach())['score_map_ctr'], base.detach())
    prior = BandGroupedHiViTAdapter(32, num_groups=4, fuse_init=1e-3)
    audit = prior.freeze_audit()
    assert audit['trainable'] > 0
    assert all(not prior.group_proj[i].weight.requires_grad for i in range(prior.num_groups))
    assert prior.group_prompt.requires_grad
    assert prior.adapter_up.weight.requires_grad and prior.interaction_out.weight.requires_grad
    # Zero output projections are a safe production default.  Use tiny values
    # only in this synthetic gradient check so all PEFT paths are exercised.
    with torch.no_grad():
        prior.adapter_up.weight.fill_(1e-3)
        prior.interaction_out.weight.fill_(1e-3)
    prior_input = torch.randn(2, 16, 32, 32)
    prior_out = prior(prior_input, 16)
    assert prior_out.shape == (2, 16, 32)
    prior_out.mean().backward()
    for parameter in (prior.group_prompt, prior.adapter_down.weight,
                      prior.adapter_up.weight, prior.interaction.in_proj_weight,
                      prior.interaction_out.weight, prior.fuse):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
    missing, unexpected = prior.load_state_dict({'fuse': torch.ones_like(prior.fuse)}, strict=False)
    assert len(missing) > 0 and len(unexpected) == 0
    # Same-name shape mismatches are filtered by the checkpoint loader rather
    # than being allowed to raise from torch.nn.Module.load_state_dict.
    with tempfile.NamedTemporaryFile(suffix='.pt') as handle:
        torch.save({'state_dict': {'fuse': torch.ones(2)}}, handle.name)
        checked = BandGroupedHiViTAdapter(32, num_groups=4, ckpt_path=handle.name)
        assert checked.loaded_audit['matched'] == 0
        assert checked.loaded_audit['mismatched'] >= 1
    prev = PrevSearchTokenFusion(32, fuse_init=0.0)
    prev.eval()
    first = prev(x.detach())
    second = prev(x.detach() + 1.0)
    assert first.shape == second.shape and prev._prev is not None
    prev.reset_temporal_state()
    assert prev._prev is None
    temporal = TemporalTokenInteractor(32, depth=2, fuse_init=1e-3, anchor_fuse=0.1)
    temporal.eval()
    frame1 = temporal(x.detach(), anchor_tokens=x.detach())
    assert temporal.temporal_tokens is not None and frame1.shape == x.shape
    frame2 = temporal(x.detach() + 0.5, anchor_tokens=x.detach())
    assert frame2.shape == x.shape and torch.isfinite(frame2).all()
    cached = temporal.temporal_tokens.clone()
    assert not cached.requires_grad
    temporal.reset_temporal_state()
    assert temporal.temporal_tokens is None
    wrapper = DMHotWrapper(32, hivit_cfg={'ENABLE': False},
                           temporal_interact_cfg={'ENABLE': True, 'FUSE_INIT': 1e-3})
    wrapper.eval()
    w1, _ = wrapper.enhance_backbone_tokens(x.detach(), anchor_tokens=x.detach())
    w2, _ = wrapper.enhance_backbone_tokens(x.detach() + 0.25, anchor_tokens=x.detach())
    assert w1.shape == w2.shape == x.shape
    wrapper.reset_temporal_state()
    assert wrapper.temporal_interact.temporal_tokens is None
    moe = HybridMoETMAdapter(32, num_experts=3, top_k=1)
    moe_out, moe_aux = moe(x.detach(), return_aux=True)
    assert moe_out.shape == x.shape and torch.isfinite(moe_aux['loss_moe_lb'])
    moe_aux['loss_moe_lb'].backward()
    assert moe.router.weight.grad is not None
    ema_source = torch.nn.Linear(4, 4)
    ema = ModelEMA(ema_source, decay=0.5)
    before = ema.ema.weight.detach().clone()
    with torch.no_grad():
        ema_source.weight.add_(2.0)
    ema.update(ema_source)
    assert torch.allclose(ema.ema.weight, 0.5 * before + 0.5 * ema_source.weight)
    print('smoke_test: PASS (Mamba/temporal reset, diffusion/DDIM, HiViT freeze + PEFT gradients, '
          'checkpoint mismatch audit, previous-token reset, MoE, disabled equivalence, EMA)')


if __name__ == '__main__':
    main()
