"""Legacy history adapters retained for historical GMMT experiments."""

import math
import torch
from torch import nn
from torch.nn import functional as F

from .gmmt_target import bbox_mask


class TemporalTargetContext(nn.Module):
    def __init__(self, condition_channels=128, feature_channels=768, use_state=False):
        super().__init__()
        self.use_state = use_state
        self.rgb_gate = nn.Conv2d(2 * condition_channels, condition_channels, 1)
        self.spectral_gate = nn.Conv2d(2 * condition_channels, condition_channels, 1)
        # Start close to the first-frame path, including for a wrong template.
        nn.init.zeros_(self.rgb_gate.weight)
        nn.init.zeros_(self.spectral_gate.weight)
        nn.init.constant_(self.rgb_gate.bias, -3.0)
        nn.init.constant_(self.spectral_gate.bias, -3.0)
        if use_state:
            self.state_query = nn.Linear(feature_channels, condition_channels)
            self.search_key = nn.Conv2d(feature_channels, condition_channels, 1)
            self.state_scale = nn.Parameter(torch.zeros(()))

    def blend(self, first_rgb, first_spectral, history_rgb, history_spectral, quality):
        if history_rgb is None:
            return first_rgb, first_spectral
        q = quality.reshape(-1, 1, 1, 1).to(first_rgb.dtype).clamp(0, 1)
        rgb_gate = torch.sigmoid(self.rgb_gate(torch.cat((first_rgb, history_rgb), 1))) * q
        spectral_gate = torch.sigmoid(self.spectral_gate(
            torch.cat((first_spectral, history_spectral), 1))) * q
        return (first_rgb + rgb_gate * (history_rgb - first_rgb),
                first_spectral + spectral_gate * (history_spectral - first_spectral))

    @staticmethod
    def state_from_feature(feature, predicted_cxcywh):
        """Pool the predicted target from the preceding generated search map."""
        cx, cy, width, height = predicted_cxcywh.detach().unbind(-1)
        xywh = torch.stack((cx - width / 2, cy - height / 2, width, height), -1)
        mask = bbox_mask(xywh, feature.shape[-1]).to(feature.dtype)[:, None]
        return (feature * mask).flatten(2).sum(-1) / mask.flatten(2).sum(-1).clamp_min(1)

    def weight_search(self, generated, state):
        if not self.use_state or state is None:
            return generated
        query = F.normalize(self.state_query(state), dim=-1)
        key = F.normalize(self.search_key(generated), dim=1)
        response = (key * query[:, :, None, None]).sum(dim=1, keepdim=True)
        return generated * (1 + torch.tanh(self.state_scale) * response)


class SpatioSpectralTemporalContext(nn.Module):
    """First-frame anchor, learned history reliability, and recurrent target tokens."""

    def __init__(self, condition_channels=128, feature_channels=768, num_tokens=4):
        super().__init__()
        self.grid_size = math.isqrt(num_tokens)
        if self.grid_size ** 2 != num_tokens:
            raise ValueError('Target token count must be a square number')
        self.num_tokens = num_tokens
        self.rgb_gate = nn.Conv2d(2 * condition_channels, condition_channels, 1)
        self.spectral_gate = nn.Conv2d(2 * condition_channels, condition_channels, 1)
        for gate in (self.rgb_gate, self.spectral_gate):
            nn.init.zeros_(gate.weight)
            nn.init.constant_(gate.bias, -3.0)
        self.reliability = nn.Sequential(
            nn.LayerNorm(6 * condition_channels),
            nn.Linear(6 * condition_channels, condition_channels), nn.SiLU(),
            nn.Linear(condition_channels, 1))
        self.score_logit = nn.Linear(1, 1, bias=False)
        self.initial_projection = nn.Linear(2 * feature_channels, feature_channels)
        self.update_projection = nn.Linear(3 * feature_channels, feature_channels)
        self.recurrent = nn.GRUCell(feature_channels, feature_channels)
        self.slot_embedding = nn.Parameter(torch.zeros(1, num_tokens, feature_channels))
        self.state_query = nn.Linear(feature_channels, condition_channels)
        self.search_key = nn.Conv2d(feature_channels, condition_channels, 1)
        # A small active path gives recurrent tokens tracking gradients from
        # the first step while keeping the first-frame-only path unchanged.
        self.state_scale = nn.Parameter(torch.tensor(0.05))

    def blend(self, first_rgb, first_spectral, history_rgb, history_spectral, quality):
        if history_rgb is None:
            return first_rgb, first_spectral, first_rgb.new_ones(first_rgb.shape[0])
        summaries = [feature.mean(dim=(2, 3)) for feature in
                     (first_rgb, history_rgb, first_spectral, history_spectral)]
        summaries.append((first_rgb - history_rgb).abs().mean(dim=(2, 3)))
        summaries.append((first_spectral - history_spectral).abs().mean(dim=(2, 3)))
        score = quality.reshape(-1, 1).to(first_rgb.dtype).clamp(0, 1)
        reliability = torch.sigmoid((self.reliability(torch.cat(summaries, dim=1)) +
                                     self.score_logit(score)).squeeze(-1))
        q = reliability[:, None, None, None] * quality.reshape(-1, 1, 1, 1).clamp(0, 1)
        rgb_gate = torch.sigmoid(self.rgb_gate(torch.cat((first_rgb, history_rgb), 1))) * q
        spectral_gate = torch.sigmoid(self.spectral_gate(
            torch.cat((first_spectral, history_spectral), 1))) * q
        return (first_rgb + rgb_gate * (history_rgb - first_rgb),
                first_spectral + spectral_gate * (history_spectral - first_spectral),
                reliability)

    def _sample_box_tokens(self, feature, xywh):
        if feature.ndim != 4 or xywh.ndim != 2 or xywh.shape[-1] != 4:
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
        rgb = self._sample_box_tokens(rgb_template, template_xywh)
        spectral = self._sample_box_tokens(spectral_template, template_xywh)
        return self.initial_projection(torch.cat((rgb, spectral), -1)) + self.slot_embedding

    @staticmethod
    def conditioning_tokens(first_tokens, updated_tokens=None):
        """Keep the first-template slots intact beside the propagated slots."""
        if first_tokens is None:
            return updated_tokens
        if updated_tokens is None:
            return first_tokens
        if first_tokens.shape != updated_tokens.shape:
            raise ValueError('First and propagated target token shapes must agree')
        return torch.cat((first_tokens, updated_tokens), dim=1)

    def update_tokens(self, previous, generated, rgb_search, spectral_search,
                      predicted_cxcywh, quality=None):
        if previous.ndim != 3 or previous.shape[1] != self.num_tokens:
            raise ValueError('Expected a batch of propagated target tokens')
        center_x, center_y, width, height = predicted_cxcywh.detach().unbind(-1)
        xywh = torch.stack((center_x - width / 2, center_y - height / 2,
                            width, height), -1)
        observations = [self._sample_box_tokens(feature, xywh)
                        for feature in (generated, rgb_search, spectral_search)]
        update = self.update_projection(torch.cat(observations, -1))
        batch, count, channels = previous.shape
        result = self.recurrent(update.reshape(-1, channels),
                                previous.reshape(-1, channels)).reshape(batch, count, channels)
        if quality is not None:
            q = quality.reshape(batch, 1, 1).clamp(0, 1)
            result = previous + q * (result - previous)
        return result

    def weight_search(self, generated, state_tokens):
        if state_tokens is None:
            return generated
        query = F.normalize(self.state_query(state_tokens), dim=-1)
        key = F.normalize(self.search_key(generated), dim=1)
        response = torch.einsum('bkc,bchw->bkhw', query, key).mean(dim=1, keepdim=True)
        return generated * (1 + torch.tanh(self.state_scale) * response)


def crop_predicted_history(search, predicted_cxcywh, output_size=128, factor=2.0):
    """Crop a template from a preceding processed search using its prediction.

    Coordinates are relative to the search image, so this never uses a
    current or future ground-truth box. Returns the predicted box expressed
    in the new template crop for the modality matchers.
    """
    cx, cy, width, height = predicted_cxcywh.detach().unbind(-1)
    width = width.clamp(0.01, 1)
    height = height.clamp(0.01, 1)
    side = factor * (width * height).sqrt()
    axis = (torch.arange(output_size, device=search.device, dtype=search.dtype) + 0.5) / output_size - 0.5
    grid_y = cy[:, None, None] + side[:, None, None] * axis[None, :, None]
    grid_x = cx[:, None, None] + side[:, None, None] * axis[None, None, :]
    grid = torch.stack((grid_x.expand(-1, output_size, -1),
                        grid_y.expand(-1, -1, output_size)), -1) * 2 - 1
    template = F.grid_sample(search, grid, mode="bilinear", padding_mode="border",
                             align_corners=False)
    crop_box = torch.stack((0.5 - width / (2 * side), 0.5 - height / (2 * side),
                            width / side, height / side), -1)
    return template, crop_box
