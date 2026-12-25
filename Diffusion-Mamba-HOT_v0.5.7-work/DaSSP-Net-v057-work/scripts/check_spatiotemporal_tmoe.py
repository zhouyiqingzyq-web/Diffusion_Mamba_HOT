"""Check checkpoint equivalence, domains, temporal features, and gradients."""

from copy import deepcopy
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lib.config.vipt.config import cfg, update_config_from_file
from lib.models.vipt import build_viptrack
from lib.models.vipt.temporal_context import crop_predicted_history


def config(name):
    result = deepcopy(cfg)
    update_config_from_file(f'experiments/vipt/{name}.yaml', result)
    return result


def inputs(device, hsi_bands):
    torch.manual_seed(123)
    template = torch.randn(1, 3 + hsi_bands, 128, 128, device=device)
    search = torch.randn(1, 3 + hsi_bands, 256, 256, device=device)
    box = torch.tensor([[.25, .25, .50, .50]], device=device)
    return template, search, box


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('This check requires a visible CUDA device')
    device = torch.device('cuda:0')
    new_cfg = config('deep_all_spatiotemporal_tmoe_in32')
    old_cfg = config('deep_all_gmmt_target_residual_track_in32')
    model = build_viptrack(new_cfg, training=True).to(device).eval()
    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    assert any('.tmoe_' in name for name, _ in trainable)
    assert all(name.startswith(('backbone.blocks.', 'temporal_context.', 'gmmt_head.'))
               for name, _ in trainable)
    assert all(not p.requires_grad for p in model.gmmt.parameters())

    reference = build_viptrack(old_cfg, training=False).to(device).eval()
    checkpoint = torch.load(new_cfg.MODEL.TEMPORAL.INIT_FILE,
                            map_location='cpu', weights_only=False)['net']
    reference.load_state_dict(checkpoint, strict=True)
    with torch.no_grad():
        template, search, box = inputs(device, 16)
        torch.manual_seed(777)
        expected = reference(template, search, template_bbox=box)
        torch.manual_seed(777)
        actual = model(template, search, template_bbox=box)
        for key in ('score_map', 'pred_boxes', 'size_map', 'offset_map'):
            error = (expected[key] - actual[key]).abs().max().item()
            assert error < 2e-5, (key, error)
        print('Zero-output TMoE preserves the residual checkpoint prediction')
    del reference
    torch.cuda.empty_cache()

    for domain, bands in [('VIS', 16), ('NIR', 25), ('RedNIR', 15)]:
        template, search, box = inputs(device, bands)
        with torch.no_grad():
            first = model(template, search, template_bbox=box,
                          return_generated_feature=True)
            predicted = first['pred_boxes'][:, 0].detach()
            history, history_box = crop_predicted_history(search, predicted)
            context = model.temporal_context
            tokens = context.initial_tokens(first['state_template_rgb'],
                                            first['state_template_spectral'], box)
            tokens = context.update_tokens(tokens, first['generated_feature'],
                                           first['state_search_rgb'],
                                           first['state_search_spectral'], predicted)
            second = model(template, search, template_bbox=box,
                           history_template=history, history_bbox=history_box,
                           history_quality=box.new_ones(1), state_tokens=tokens,
                           return_generated_feature=True)
        assert tokens.shape == (1, new_cfg.MODEL.TEMPORAL.NUM_TOKENS, 768)
        assert second['generated_feature'].shape == (1, 768, 16, 16)
        assert second['state_search_spectral'].shape == (1, 768, 16, 16)
        assert 0 < second['temporal_reliability'].item() < 1
        assert torch.isfinite(second['score_map']).all()
        print(domain, 'tokens', tuple(tokens.shape), 'score',
              float(second['score_map'].max()), 'reliability',
              float(second['temporal_reliability'].item()))

    model.train()
    template, search, box = inputs(device, 16)
    with torch.no_grad():
        first = model(template, search, template_bbox=box,
                      infer_for_context=True, return_generated_feature=True)
        predicted = first['pred_boxes'][:, 0].detach()
        history, history_box = crop_predicted_history(search, predicted)
    context = model.temporal_context
    tokens = context.initial_tokens(first['state_template_rgb'].detach(),
                                    first['state_template_spectral'].detach(), box)
    tokens = context.update_tokens(tokens, first['generated_feature'].detach(),
                                   first['state_search_rgb'].detach(),
                                   first['state_search_spectral'].detach(), predicted)
    second = model(template, search, template_bbox=box, search_bbox=box,
                   history_template=history, history_bbox=history_box,
                   history_quality=box.new_ones(1), state_tokens=tokens)
    loss = second['score_map'].square().mean() + second['gmmt_loss'] * 0.1 + \
           second['temporal_reliability'].mean() * 0.1
    assert math.isfinite(loss.item())
    loss.backward()
    tmoe_grad = sum(p.grad.abs().sum().item() for name, p in trainable
                    if '.tmoe_' in name and p.grad is not None)
    context_grad = sum(p.grad.abs().sum().item() for name, p in trainable
                       if name.startswith('temporal_context.') and p.grad is not None)
    assert tmoe_grad > 0 and context_grad > 0, (tmoe_grad, context_grad)
    print('Backward gradients: TMoE', tmoe_grad, 'temporal', context_grad)


if __name__ == '__main__':
    main()
