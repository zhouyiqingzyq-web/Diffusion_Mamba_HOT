"""Low-rank routed experts conditioned on RGB, HSI prompt and target state.

The frozen ViT projection stays intact. This module is inspired by SPMTrack's
routed low-rank adapters, but its RGB/HSI/query-conditioned router and value
mixing are specific to this project; it is not an implementation of SPMTrack.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


class SpectralTemporalMoE(nn.Module):
    def __init__(self, dim, out_dim, rank=8, num_experts=4, alpha=8.0):
        super().__init__()
        if rank < 1 or num_experts < 2:
            raise ValueError('TMoE needs a positive rank and at least two experts')
        self.down = nn.Linear(dim, rank, bias=False)
        self.rgb_down = nn.Linear(dim, rank, bias=False)
        self.spectral_down = nn.Linear(dim, rank, bias=False)
        self.experts = nn.ParameterList([
            nn.Parameter(torch.zeros(out_dim, rank)) for _ in range(num_experts)])
        self.route_norm = nn.LayerNorm(4 * dim)
        self.router = nn.Linear(4 * dim, num_experts)
        self.scale = alpha / rank
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.rgb_down.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.spectral_down.weight, a=math.sqrt(5))

    def forward(self, x, spectral_prompt, state_tokens=None, rgb_tokens=None):
        if spectral_prompt is None or spectral_prompt.shape != x.shape:
            raise ValueError('TMoE requires an aligned, explicit spectral prompt')
        if rgb_tokens is None or rgb_tokens.shape != x.shape:
            raise ValueError('TMoE requires aligned RGB-only patch tokens')
        if state_tokens is None:
            state_context = torch.zeros_like(x)
        else:
            if state_tokens.ndim != 3 or state_tokens.shape[0] != x.shape[0] or \
                    state_tokens.shape[2] != x.shape[2]:
                raise ValueError('State tokens must have shape [batch, tokens, channels]')
            query = F.normalize(x, dim=-1)
            key = F.normalize(state_tokens, dim=-1)
            attention = torch.matmul(query, key.transpose(1, 2)).softmax(dim=-1)
            state_context = torch.matmul(attention, state_tokens)
        route = self.router(self.route_norm(torch.cat(
            (x, rgb_tokens, spectral_prompt, state_context), dim=-1))).softmax(dim=-1)
        rgb_low = self.rgb_down(rgb_tokens)
        spectral_low = self.spectral_down(spectral_prompt)
        # The shared low-rank value explicitly mixes the aligned pseudo-color
        # and spectral signals.  Routed outputs remain zero at initialization.
        compressed = self.down(x) + 0.25 * (
            rgb_low + spectral_low + rgb_low * spectral_low)
        result = None
        for index, expert in enumerate(self.experts):
            branch = F.linear(compressed, expert) * route[..., index, None]
            result = branch if result is None else result + branch
        return result * self.scale


class SerialTMoEBlock(nn.Module):
    """A post-transformer residual MoE using SPMTrack's token-routed low-rank form.

    SPMTrack attaches TMoE to frozen linear layers. This serial placement after
    a full ViT block is an explicit adaptation, not the original insertion.
    The ViPT HSI prompt is already fused into the input tokens.
    """

    def __init__(self, dim, rank=64, num_experts=4, alpha=64.0):
        super().__init__()
        if rank < 1 or num_experts < 2:
            raise ValueError('Serial TMoE needs positive rank and at least two experts')
        self.norm = nn.LayerNorm(dim)
        self.compress = nn.Linear(dim, rank, bias=False)
        self.router = nn.Linear(dim, num_experts, bias=False)
        self.experts = nn.ParameterList([
            nn.Parameter(torch.zeros(dim, rank)) for _ in range(num_experts)])
        self.scale = alpha / rank
        nn.init.kaiming_uniform_(self.compress.weight, a=math.sqrt(5))

    def forward(self, tokens):
        if tokens.ndim != 3:
            raise ValueError('Serial TMoE expects [batch, tokens, channels]')
        normalized = self.norm(tokens)
        route = self.router(normalized).softmax(dim=-1)
        compressed = self.compress(normalized)
        delta = sum(F.linear(compressed, expert) * route[..., index, None]
                    for index, expert in enumerate(self.experts))
        return tokens + delta * self.scale


class RoutedLowRankDelta(nn.Module):
    """SPMTrack-style routed low-rank delta for one Transformer projection.

    The zero output initialization follows SPMTrack's ``lora`` option. It
    preserves the copied ViPT projection until this adapter is trained.
    """

    def __init__(self, in_dim, out_dim, rank=64, num_experts=4, alpha=64.0):
        super().__init__()
        if rank < 1 or num_experts < 2:
            raise ValueError('Projection TMoE needs positive rank and at least two experts')
        self.compress = nn.Linear(in_dim, rank, bias=False)
        self.router = nn.Linear(in_dim, num_experts, bias=False)
        self.experts = nn.ParameterList([
            nn.Parameter(torch.zeros(out_dim, rank)) for _ in range(num_experts)])
        self.scale = alpha / rank
        nn.init.kaiming_uniform_(self.compress.weight, a=math.sqrt(5))

    def forward(self, tokens):
        weights = self.router(tokens).softmax(dim=-1)
        compressed = self.compress(tokens)
        delta = sum(F.linear(compressed, expert) * weights[..., index, None]
                    for index, expert in enumerate(self.experts))
        return delta * self.scale


class LinearWithTMoE(nn.Module):
    """Trainable projection plus a routed delta inside a trainable ViPT block."""

    def __init__(self, linear, rank=64, num_experts=4, alpha=64.0):
        super().__init__()
        if not isinstance(linear, nn.Linear):
            raise TypeError('LinearWithTMoE requires a Linear projection')
        self.linear = linear
        self.tmoe = RoutedLowRankDelta(linear.in_features, linear.out_features,
                                       rank, num_experts, alpha)

    def forward(self, tokens):
        return self.linear(tokens) + self.tmoe(tokens)


class QKVWithTMoE(nn.Module):
    """Split Q, K and V as SPMTrack does when wrapping a timm QKV layer."""

    def __init__(self, linear, rank=64, num_experts=4, alpha=64.0):
        super().__init__()
        if not isinstance(linear, nn.Linear) or linear.out_features != 3 * linear.in_features:
            raise ValueError('QKVWithTMoE requires a packed three-way QKV Linear')
        dim = linear.in_features
        bias = linear.bias is not None
        self.q = LinearWithTMoE(nn.Linear(dim, dim, bias=bias), rank, num_experts, alpha)
        self.k = LinearWithTMoE(nn.Linear(dim, dim, bias=bias), rank, num_experts, alpha)
        self.v = LinearWithTMoE(nn.Linear(dim, dim, bias=bias), rank, num_experts, alpha)
        self.copy_base_from(linear)

    @torch.no_grad()
    def copy_base_from(self, linear):
        dim = linear.in_features
        for index, part in enumerate((self.q, self.k, self.v)):
            part.linear.weight.copy_(linear.weight[index * dim:(index + 1) * dim])
            if linear.bias is not None:
                part.linear.bias.copy_(linear.bias[index * dim:(index + 1) * dim])

    def forward(self, tokens):
        return torch.cat((self.q(tokens), self.k(tokens), self.v(tokens)), dim=-1)
