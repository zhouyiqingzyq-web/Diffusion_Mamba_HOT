"""Target-query variants and detached backbone-query transfer.

This is a temporal extension of DaSSP-Net.  The original DaSSP-Net uses the
first-frame image template directly and does not construct these target tokens.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


class FirstFrameTargetTokens(nn.Module):
    """Keep a fixed first-frame target anchor beside a propagated query."""

    def __init__(self, feature_channels=768, num_tokens=4):
        super().__init__()
        self.grid_size = math.isqrt(num_tokens)
        if self.grid_size ** 2 != num_tokens:
            raise ValueError('Target token count must be a positive square number')
        self.num_tokens = num_tokens
        self.initial_projection = nn.Linear(2 * feature_channels, feature_channels)
        self.slot_embedding = nn.Parameter(torch.zeros(1, num_tokens, feature_channels))

    def _sample_box_tokens(self, feature, xywh):
        if feature.ndim != 4 or xywh.ndim != 2 or xywh.shape != (feature.shape[0], 4):
            raise ValueError('Target tokens need [B,C,H,W] features and [B,4] boxes')
        left, top, width, height = xywh.unbind(-1)
        axis = ((torch.arange(self.grid_size, device=feature.device,
                              dtype=feature.dtype) + 0.5) / self.grid_size)
        grid_x = left[:, None, None] + width[:, None, None] * axis[None, None, :]
        grid_y = top[:, None, None] + height[:, None, None] * axis[None, :, None]
        grid = torch.stack((grid_x.expand(-1, self.grid_size, -1),
                            grid_y.expand(-1, -1, self.grid_size)), -1).clamp(0, 1) * 2 - 1
        return F.grid_sample(feature, grid, mode='bilinear', padding_mode='border',
                             align_corners=False).flatten(2).transpose(1, 2)

    def initial_tokens(self, rgb_template, spectral_template, template_xywh):
        if rgb_template.shape != spectral_template.shape:
            raise ValueError('RGB and HSI template features must have matching shapes')
        rgb = self._sample_box_tokens(rgb_template, template_xywh)
        spectral = self._sample_box_tokens(spectral_template, template_xywh)
        return self.initial_projection(torch.cat((rgb, spectral), -1)) + self.slot_embedding

    @staticmethod
    def conditioning_tokens(first_tokens, query_tokens):
        if first_tokens is None or query_tokens is None or first_tokens.shape != query_tokens.shape:
            raise ValueError('Fixed anchor and propagated query must have matching shapes')
        return torch.cat((first_tokens, query_tokens), dim=1)


class LearnedTrackQuery(nn.Module):
    """SPMTrack-style learned base query, added again at every search frame."""

    def __init__(self, feature_channels=768, num_tokens=1):
        super().__init__()
        if num_tokens < 1:
            raise ValueError('Track query needs at least one token')
        self.num_tokens = num_tokens
        self.track_query = nn.Parameter(torch.empty(1, num_tokens, feature_channels))
        self.query_embed = nn.Parameter(torch.empty(1, num_tokens, feature_channels))
        nn.init.trunc_normal_(self.track_query, std=0.02)
        nn.init.trunc_normal_(self.query_embed, std=0.02)

    def initial_query(self, batch_size):
        if batch_size < 1:
            raise ValueError('Track query needs a positive batch size')
        return (self.track_query + self.query_embed).expand(batch_size, -1, -1)

    def next_query(self, output, previous):
        return detached_backbone_query(output, previous) + self.initial_query(previous.shape[0])


def detached_backbone_query(output, previous):
    """Read the current ViT query for the next frame without using box or score."""
    query = output.get('backbone_query_tokens')
    if query is None or query.shape != previous.shape:
        raise ValueError('Direct query transfer requires matching backbone query tokens')
    return query.detach()


class LayerwiseSpectralQuery(nn.Module):
    """Project the first target into stage anchors; carry one state per stage.

    The target-conditioned initialization adapts this project's existing
    FirstFrameTargetTokens. Per-stage recurrence and HSI prototypes are new
    research components, not parts of the original DaSSP-Net or SPMTrack.
    """

    def __init__(self, channels=768, slots=4, stages=12, prototype_momentum=0.1):
        super().__init__()
        if stages < 1 or not 0 < prototype_momentum <= 1:
            raise ValueError('Invalid stage count or prototype momentum')
        self.initializer = FirstFrameTargetTokens(channels, slots)
        self.stage_embedding = nn.Parameter(torch.zeros(stages, 1, 1, channels))
        self.state_weight = nn.Parameter(torch.full((stages,), 0.1))
        self.stage_norms = nn.ModuleList([nn.LayerNorm(channels) for _ in range(stages)])
        self.prototype_momentum = prototype_momentum
        nn.init.trunc_normal_(self.stage_embedding, std=0.02)

    def initialize(self, rgb, spectral, xywh):
        base = self.initializer.initial_tokens(rgb, spectral, xywh)
        anchors = base.unsqueeze(0) + self.stage_embedding
        sampled_hsi = self.initializer._sample_box_tokens(spectral, xywh)
        prototype = F.normalize(sampled_hsi.mean(1), dim=-1)
        # [B,L,Q,C] is easier to pass through DDP and checkpoint than a list.
        return anchors.permute(1, 0, 2, 3).contiguous(), prototype

    def stage_input(self, stage, current, previous, anchors):
        if previous.shape != anchors.shape or previous.ndim != 4:
            raise ValueError('Layer states and fixed anchors must be [B,L,Q,C]')
        return self.stage_norms[stage](
            current + anchors[:, stage] +
            torch.tanh(self.state_weight[stage]) * previous[:, stage])

    def advance(self, output, fixed_prototype, previous_prototype):
        """Unconditional score-free state transition, shared by train and test."""
        states = output['layer_query_states'].detach()
        candidate = output['spectral_candidate'].detach()
        if states.ndim != 4 or candidate.shape != fixed_prototype.shape:
            raise ValueError('Invalid layer query or spectral candidate shape')
        momentum = self.prototype_momentum
        prototype = F.normalize(
            (1 - momentum) * previous_prototype + momentum * candidate, dim=-1)
        return states, prototype.detach()


def crop_predicted_template(search, boxes_cxcywh, output_size=128, factor=2.0):
    """Create next-frame RGB+HSI template from this processed search crop.

    Both training and testing call this exact sampler on the full channel
    tensor. Coordinates are normalized to the processed search crop. The box
    is detached because this is a discrete tracking state transition.
    """
    if search.ndim != 4 or boxes_cxcywh.shape != (search.shape[0], 4):
        raise ValueError('Search and predicted box shapes do not match')
    cx, cy, width, height = boxes_cxcywh.detach().unbind(-1)
    width, height = width.clamp(0.01, 1), height.clamp(0.01, 1)
    side = factor * (width * height).sqrt()
    axis = (torch.arange(output_size, device=search.device, dtype=search.dtype) + 0.5
            ) / output_size - 0.5
    grid_y = cy[:, None, None] + side[:, None, None] * axis[None, :, None]
    grid_x = cx[:, None, None] + side[:, None, None] * axis[None, None, :]
    grid = torch.stack((grid_x.expand(-1, output_size, -1),
                        grid_y.expand(-1, -1, output_size)), -1) * 2 - 1
    return F.grid_sample(search, grid, mode='bilinear',
                         padding_mode='border', align_corners=False).detach()
