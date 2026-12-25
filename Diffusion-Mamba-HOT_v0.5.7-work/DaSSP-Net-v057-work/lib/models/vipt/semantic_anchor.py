"""First-frame language conditioning for the layerwise HSI tracker.

The frozen Qwen text vector is supplied by the data pipeline. This adapter is
new to this project; neither DaSSP-Net nor ReasoningTrack provides its HSI gate.
"""

import torch
from torch import nn
from torch.nn import functional as F


class PriorTransformerLayer(nn.Module):
    """A bottleneck query Transformer that reads one fixed prior source.

    The last projection starts at zero so the new layer is initially an
    identity. Layers are shared across
    the selected ViPT stages, rather than copying the ViPT backbone.
    """

    def __init__(self, channels, width):
        super().__init__()
        self.query_down = nn.Linear(channels, width)
        self.prior_down = nn.Linear(channels, width)
        self.self_norm = nn.LayerNorm(width)
        self.cross_norm = nn.LayerNorm(width)
        self.prior_norm = nn.LayerNorm(width)
        self.ffn_norm = nn.LayerNorm(width)
        self.self_attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.cross_attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(),
                                 nn.Linear(2 * width, width))
        self.query_up = nn.Linear(width, channels)
        nn.init.zeros_(self.query_up.weight)
        nn.init.zeros_(self.query_up.bias)

    def forward(self, query, prior, padding=None):
        if (query.ndim != 3 or prior.ndim != 3 or query.shape[0] != prior.shape[0]
                or query.shape[-1] != self.query_down.in_features
                or prior.shape[-1] != self.prior_down.in_features
                or prior.shape[1] == 0):
            raise ValueError('Query and prior Transformer inputs are incompatible')
        if padding is not None and (padding.shape != prior.shape[:2] or
                                    not bool((~padding).any(dim=1).all())):
            raise ValueError('Prior padding must leave a token for every sample')
        with torch.autocast(device_type=query.device.type, enabled=False):
            q = self.query_down(query.float())
            p = self.prior_norm(self.prior_down(prior.float()))
            normalized = self.self_norm(q)
            q = q + self.self_attention(normalized, normalized, normalized,
                                        need_weights=False)[0]
            q = q + self.cross_attention(self.cross_norm(q), p, p,
                                         key_padding_mask=padding,
                                         need_weights=False)[0]
            q = q + self.ffn(self.ffn_norm(q))
            delta = self.query_up(q)
        return query + (0.1 * delta).to(query.dtype)


class QueryToSearchAdapter(nn.Module):
    """Let surviving search tokens read a prior-conditioned target Query."""

    def __init__(self, channels, width):
        super().__init__()
        self.search_down = nn.Linear(channels, width)
        self.query_down = nn.Linear(channels, width)
        self.search_norm = nn.LayerNorm(width)
        self.query_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.search_up = nn.Linear(width, channels)
        nn.init.zeros_(self.search_up.weight)
        nn.init.zeros_(self.search_up.bias)

    def forward(self, search, query):
        if (search.ndim != 3 or query.ndim != 3 or
                search.shape[0] != query.shape[0] or
                search.shape[-1] != self.search_down.in_features or
                query.shape[-1] != self.query_down.in_features):
            raise ValueError('Search and target Query adapter inputs disagree')
        with torch.autocast(device_type=search.device.type, enabled=False):
            s = self.search_norm(self.search_down(search.float()))
            q = self.query_norm(self.query_down(query.float()))
            delta = self.attention(s, q, q, need_weights=False)[0]
            delta = self.search_up(delta)
        return search + (0.1 * delta).to(search.dtype)


class FixedSemanticAnchor(nn.Module):
    def __init__(self, text_dim=2048, channels=768, max_bands=25,
                 token_mode=False, query_stages=(2, 5, 8, 11),
                 structured_fusion=False, serial_fusion=False,
                 serial_width=256, serial_depth=2, dynamic_qwen=False,
                 offline_frame_visual=False):
        super().__init__()
        self.text_dim = text_dim
        self.max_bands = max_bands
        self.token_mode = bool(token_mode)
        self.structured_fusion = bool(structured_fusion)
        self.serial_fusion = bool(serial_fusion)
        self.dynamic_qwen = bool(dynamic_qwen)
        self.offline_frame_visual = bool(offline_frame_visual)
        if self.dynamic_qwen and self.offline_frame_visual:
            raise ValueError('Online Qwen and offline frame visual priors are exclusive')
        if self.offline_frame_visual and not self.serial_fusion:
            raise ValueError('Offline frame visual priors require ordered token fusion')
        if self.dynamic_qwen and not self.serial_fusion:
            raise ValueError('Per-frame Qwen requires the ordered token interface')
        if self.structured_fusion and not self.token_mode:
            raise ValueError('Structured fusion requires Qwen token priors')
        if self.serial_fusion and (not self.structured_fusion or
                                   serial_width < 4 or serial_width % 4 or
                                   serial_depth < 1):
            raise ValueError('Serial fusion requires structured token priors and valid adapters')
        self.query_stages = tuple(query_stages)
        self.text_projection = nn.Sequential(nn.LayerNorm(text_dim),
                                             nn.Linear(text_dim, channels),
                                             nn.LayerNorm(channels))
        self.band_projection = nn.Sequential(
            nn.LayerNorm(channels + 2 * max_bands),
            nn.Linear(channels + 2 * max_bands, 128), nn.GELU(),
            nn.Linear(128, max_bands))
        self.local_projection = nn.Conv2d(channels, channels, 1, bias=False)
        self.query_scale = nn.Parameter(torch.tensor(0.1))
        self.local_scale = nn.Parameter(torch.tensor(0.1))
        nn.init.zeros_(self.band_projection[-1].weight)
        nn.init.zeros_(self.band_projection[-1].bias)
        nn.init.zeros_(self.local_projection.weight)
        if self.token_mode:
            # Separate Qwen visual/text domains; the pre-existing language path
            # remains unchanged for strict v1 checkpoint transfer.
            self.text_token_projection = nn.Sequential(
                nn.LayerNorm(text_dim), nn.Linear(text_dim, channels), nn.LayerNorm(channels))
            self.visual_token_projection = nn.Sequential(
                nn.LayerNorm(text_dim), nn.Linear(text_dim, channels), nn.LayerNorm(channels))
            self.prototype_norm = nn.LayerNorm(channels)
            self.query_norm = nn.LayerNorm(channels)
            self.prior_attention = nn.MultiheadAttention(channels, 8, batch_first=True)
            self.prior_scale = nn.Parameter(torch.ones(()))
            nn.init.zeros_(self.prior_attention.out_proj.weight)
            nn.init.zeros_(self.prior_attention.out_proj.bias)
        if self.structured_fusion:
            # Keep the v2 attention intact for checkpoint transfer. These
            # additional reads start as exact zero residuals.
            # Share the projection across sources to limit extra capacity on
            # HOT2023; source identity is represented by small role vectors.
            self.structured_attention = nn.MultiheadAttention(
                channels, 8, batch_first=True)
            self.source_roles = nn.Parameter(torch.zeros(4, 1, channels))
            self.online_prototype_norm = nn.LayerNorm(channels)
            self.structured_scale = nn.Parameter(torch.ones(()))
            self.target_match_weight = nn.Parameter(torch.zeros(channels))
            self.target_match_scale = nn.Parameter(torch.ones(()))
            nn.init.zeros_(self.structured_attention.out_proj.weight)
            nn.init.zeros_(self.structured_attention.out_proj.bias)
        if self.serial_fusion:
            self.serial_text = nn.ModuleList(
                PriorTransformerLayer(channels, serial_width)
                for _ in range(serial_depth))
            self.serial_spectral = nn.ModuleList(
                PriorTransformerLayer(channels, serial_width)
                for _ in range(serial_depth))
            self.serial_visual = nn.ModuleList(
                PriorTransformerLayer(channels, serial_width)
                for _ in range(serial_depth))
            self.serial_text_search = QueryToSearchAdapter(channels, serial_width)
            self.serial_visual_search = QueryToSearchAdapter(channels, serial_width)
            self.serial_spectral_roles = nn.Parameter(torch.zeros(2, 1, channels))
            self.serial_visual_roles = nn.Parameter(torch.zeros(2, 1, channels))
            nn.init.trunc_normal_(self.serial_spectral_roles, std=0.02)
            nn.init.trunc_normal_(self.serial_visual_roles, std=0.02)
            self.freeze_unused_serial_parameters()
        if self.dynamic_qwen:
            # Keep first-frame identity tokens intact. These separate, initially
            # identity adapters read only the previous frame's Qwen observation.
            self.dynamic_text = PriorTransformerLayer(channels, serial_width)
            self.dynamic_visual = PriorTransformerLayer(channels, serial_width)
            self.dynamic_text_role = nn.Parameter(torch.zeros(1, 1, channels))
            self.dynamic_visual_role = nn.Parameter(torch.zeros(1, 1, channels))
            nn.init.trunc_normal_(self.dynamic_text_role, std=0.02)
            nn.init.trunc_normal_(self.dynamic_visual_role, std=0.02)
        if self.offline_frame_visual:
            # Full-frame Qwen vision tokens are not target ROI tokens. A distinct
            # identity-initialized adapter lets the target Query read the scene.
            self.offline_visual = PriorTransformerLayer(channels, serial_width)
            self.offline_visual_role = nn.Parameter(torch.zeros(1, 1, channels))
            nn.init.trunc_normal_(self.offline_visual_role, std=0.02)

    def freeze_unused_serial_parameters(self):
        """Exclude v3-only paths, including after the builder enables training."""
        if not self.serial_fusion:
            return
        for module in (self.prior_attention, self.structured_attention,
                       self.prototype_norm, self.query_norm,
                       self.online_prototype_norm, self.local_projection):
            module.requires_grad_(False)
        for parameter in (self.prior_scale, self.structured_scale,
                          self.source_roles, self.local_scale):
            parameter.requires_grad_(False)

    def _serial_prior(self, prior, padding):
        if (prior is None or padding is None or prior.ndim != 3 or
                padding.shape != prior.shape[:2] or prior.shape[1] < 11):
            raise ValueError('Serial fusion expects 10 visual and masked text tokens')
        return prior[:, :5], prior[:, 5:10], prior[:, 10:], padding[:, 10:]

    def condition_stage_text(self, query, tokens, prior, padding, stage,
                             template_count, dynamic_prior=None, dynamic_padding=None):
        if stage not in self.query_stages:
            return query, tokens
        if not self.serial_fusion:
            raise ValueError('Ordered text interface is disabled')
        if tokens.ndim != 3 or not 0 <= template_count < tokens.shape[1]:
            raise ValueError('Text interface needs surviving search tokens')
        _, _, text, text_padding = self._serial_prior(prior, padding)
        for layer in self.serial_text:
            query = layer(query, text, text_padding)
        if dynamic_prior is not None and not self.offline_frame_visual:
            if not self.dynamic_qwen or dynamic_padding is None:
                raise ValueError('Unexpected or unmasked dynamic Qwen tokens')
            _, _, current_text, current_padding = self._serial_prior(
                dynamic_prior, dynamic_padding)
            query = self.dynamic_text(query, current_text + self.dynamic_text_role,
                                      current_padding)
        search = self.serial_text_search(tokens[:, template_count:], query)
        return query, torch.cat((tokens[:, :template_count], search), dim=1)

    def condition_stage_spectral(self, query, fixed, online, stage):
        if stage not in self.query_stages:
            return query
        if (not self.serial_fusion or fixed is None or online is None or
                fixed.shape != online.shape or fixed.ndim != 2):
            raise ValueError('Ordered spectral interface needs fixed and online prototypes')
        spectral = torch.stack((fixed, online), 1) + self.serial_spectral_roles.transpose(0, 1)
        for layer in self.serial_spectral:
            query = layer(query, spectral)
        return query

    def condition_stage_visual(self, query, tokens, prior, padding, stage,
                               template_count, dynamic_prior=None, dynamic_padding=None):
        if stage not in self.query_stages:
            return query, tokens
        if not self.serial_fusion:
            raise ValueError('Ordered visual interface is disabled')
        roi, context, _, _ = self._serial_prior(prior, padding)
        if tokens.ndim != 3 or not 0 <= template_count < tokens.shape[1]:
            raise ValueError('Visual interface needs surviving search tokens')
        visual = torch.cat((roi + self.serial_visual_roles[0],
                            context + self.serial_visual_roles[1]), dim=1)
        for layer in self.serial_visual:
            query = layer(query, visual)
        if dynamic_prior is not None and self.offline_frame_visual:
            if dynamic_padding is not None or dynamic_prior.shape != (query.shape[0], 10, query.shape[-1]):
                raise ValueError('Offline frame prior must contain 10 projected scene tokens')
            query = self.offline_visual(query, dynamic_prior + self.offline_visual_role)
        elif dynamic_prior is not None:
            if not self.dynamic_qwen or dynamic_padding is None:
                raise ValueError('Unexpected or unmasked dynamic Qwen tokens')
            current_roi, current_context, _, _ = self._serial_prior(
                dynamic_prior, dynamic_padding)
            current_visual = torch.cat((current_roi, current_context), dim=1)
            query = self.dynamic_visual(
                query, current_visual + self.dynamic_visual_role)
        search = self.serial_visual_search(tokens[:, template_count:], query)
        return query, torch.cat((tokens[:, :template_count], search), dim=1)

    def project_prior(self, text_tokens, text_mask, visual_tokens):
        if not self.token_mode:
            raise ValueError('Token prior disabled in this checkpoint')
        if (text_tokens.ndim != 3 or visual_tokens.ndim != 3 or
                text_mask.shape != text_tokens.shape[:2] or
                text_tokens.shape[0] != visual_tokens.shape[0] or
                text_tokens.shape[-1] != self.text_dim or
                visual_tokens.shape[-1] != self.text_dim or
                not bool(text_mask.any(dim=1).all())):
            raise ValueError('Invalid fixed Qwen token prior')
        if self.structured_fusion and visual_tokens.shape[1] != 10:
            raise ValueError('Structured fusion expects 5 ROI and 5 context visual tokens')
        tokens = torch.cat((self.visual_token_projection(visual_tokens.float()),
                            self.text_token_projection(text_tokens.float())), dim=1)
        padding = torch.cat((torch.zeros(visual_tokens.shape[:2], device=text_mask.device,
                                          dtype=torch.bool), ~text_mask.bool()), dim=1)
        return tokens, padding

    def project_frame_visual(self, visual_tokens):
        """Project cached Qwen full-frame tokens; no Qwen model runs here."""
        if (not self.offline_frame_visual or visual_tokens.ndim != 3 or
                visual_tokens.shape[1:] != (10, self.text_dim) or
                not bool(torch.isfinite(visual_tokens).all())):
            raise ValueError('Invalid offline Qwen full-frame visual tokens')
        return self.visual_token_projection(visual_tokens.float())

    def condition_stage_query(self, query, prior, padding, prototype, stage,
                              online_prototype=None):
        if stage not in self.query_stages:
            return query
        if prior is None or padding is None or prototype is None:
            raise ValueError('Selected stage requires fixed Qwen and spectral priors')
        spectral = self.prototype_norm(prototype.float())[:, None, :]
        context = torch.cat((prior, spectral), dim=1)
        mask = torch.cat((padding, torch.zeros((padding.shape[0], 1),
                                              device=padding.device, dtype=torch.bool)), dim=1)
        delta, _ = self.prior_attention(self.query_norm(query), context, context,
                                        key_padding_mask=mask, need_weights=False)
        result = query + (0.1 * torch.tanh(self.prior_scale) * delta).to(query.dtype)
        if not self.structured_fusion:
            return result
        if online_prototype is None or online_prototype.shape != prototype.shape:
            raise ValueError('Structured fusion requires a distinct online spectral candidate')
        if prior.shape[1] < 11 or padding.shape != prior.shape[:2]:
            raise ValueError('Structured Qwen prior has invalid token layout')
        q = self.query_norm(result)
        groups = (
            (prior[:, :5], None),
            (prior[:, 5:10], None),
            (prior[:, 10:], padding[:, 10:]),
            (self.online_prototype_norm(
                online_prototype.float())[:, None, :], None))
        refinements = []
        for index, (tokens, group_padding) in enumerate(groups):
            role_tokens = tokens + self.source_roles[index]
            value, _ = self.structured_attention(
                q, role_tokens, role_tokens, key_padding_mask=group_padding,
                need_weights=False)
            refinements.append(value)
        return result + (0.1 * torch.tanh(self.structured_scale) *
                         torch.stack(refinements).mean(0)).to(query.dtype)

    def spectral_discrimination_loss(self, template, template_box, search, search_box, gate):
        """Compare current GT target spectrum with hard same-frame background."""
        if not self.token_mode:
            raise ValueError('Spectral discrimination needs token-prior experiment')
        first = template[:, 3:].float()
        current = search[:, 3:].float()
        b, bands, height, width = current.shape
        if first.shape[:2] != (b, bands) or search_box.shape != (b, 4):
            raise ValueError('HSI target/background loss input mismatch')
        def pixel_mask(box, h, w):
            yy = (torch.arange(h, device=box.device) + 0.5) / h
            xx = (torch.arange(w, device=box.device) + 0.5) / w
            left, top, bw, bh = box.float().unbind(-1)
            return ((xx[None, None, :] >= left[:, None, None]) &
                    (xx[None, None, :] < left[:, None, None] + bw[:, None, None]) &
                    (yy[None, :, None] >= top[:, None, None]) &
                    (yy[None, :, None] < top[:, None, None] + bh[:, None, None]))
        first_mask = pixel_mask(template_box, *first.shape[-2:]).flatten(1)
        current_mask = pixel_mask(search_box, height, width).flatten(1)
        losses = []
        for i in range(b):
            if not first_mask[i].any() or not current_mask[i].any() or current_mask[i].all():
                continue
            reference = first[i].flatten(1)[:, first_mask[i]].mean(1) * gate[i]
            target = current[i].flatten(1)[:, current_mask[i]].mean(1) * gate[i]
            background = current[i].flatten(1)[:, ~current_mask[i]].T * gate[i]
            ref = F.normalize(reference, dim=0, eps=1e-6)
            positive = F.cosine_similarity(ref, F.normalize(target, dim=0, eps=1e-6), dim=0)
            negative = F.cosine_similarity(background, ref[None], dim=1)
            hard = negative.topk(min(32, negative.numel())).values.mean()
            losses.append(F.softplus(5 * (hard - positive + 0.05)) / 5)
        return torch.stack(losses).mean() if losses else gate.sum() * 0

    def prepare(self, template, box_xywh, embedding):
        """Return a fixed per-sequence soft band gate and a target text token."""
        if embedding.ndim != 2 or embedding.shape != (template.shape[0], self.text_dim):
            raise ValueError('Qwen embedding shape must be [B, text_dim]')
        bands = template.shape[1] - 3
        if bands not in (15, 16, 25) or box_xywh.shape != (template.shape[0], 4):
            raise ValueError('Semantic anchor requires 15/16/25 bands and [B,4] template boxes')
        if not torch.isfinite(embedding).all():
            raise ValueError('Non-finite Qwen embedding')
        text = self.text_projection(embedding.float())
        hsi = template[:, 3:].float()
        height, width = hsi.shape[-2:]
        yy = (torch.arange(height, device=hsi.device) + 0.5) / height
        xx = (torch.arange(width, device=hsi.device) + 0.5) / width
        left, top, bw, bh = box_xywh.float().unbind(-1)
        inside = ((xx[None, None, :] >= left[:, None, None]) &
                  (xx[None, None, :] < (left + bw)[:, None, None]) &
                  (yy[None, :, None] >= top[:, None, None]) &
                  (yy[None, :, None] < (top + bh)[:, None, None])).float()
        if (inside.sum((1, 2)) == 0).any():
            raise ValueError('First-frame target box has no template pixels')
        target = (hsi * inside[:, None]).sum((2, 3)) / inside.sum((1, 2))[:, None]
        outside = 1 - inside
        background = (hsi * outside[:, None]).sum((2, 3)) / outside.sum((1, 2)).clamp_min(1)[:, None]
        pad = (0, self.max_bands - bands)
        statistics = torch.cat((F.pad(target, pad), F.pad(target - background, pad)), dim=1)
        logits = self.band_projection(torch.cat((text, statistics), dim=1))[:, :bands]
        # Zero initialized and bounded: the original HSI path remains available.
        gate = 1 + 0.25 * torch.tanh(logits)
        return text, gate

    @staticmethod
    def apply_bands(image, gate):
        if image.shape[0] != gate.shape[0] or image.shape[1] != gate.shape[1] + 3:
            raise ValueError('HSI input and semantic band gate disagree')
        return torch.cat((image[:, :3], image[:, 3:] * gate[:, :, None, None]), dim=1)

    def condition_queries(self, anchors, text):
        if anchors.ndim != 4 or anchors.shape[0] != text.shape[0] or anchors.shape[-1] != text.shape[-1]:
            raise ValueError('Query anchors and text condition disagree')
        return anchors + torch.tanh(self.query_scale) * text[:, None, None, :]

    def condition_search(self, search_map, text, target_query=None):
        """A bounded target residual before the original CENTER head."""
        if search_map.ndim != 4 or search_map.shape[:2] != text.shape:
            raise ValueError('Search map and text condition disagree')
        normalized = F.normalize(search_map.float(), dim=1)
        result = search_map
        if not self.serial_fusion:
            similarity = (normalized * F.normalize(text.float(), dim=1)
                          [:, :, None, None]).sum(1, keepdim=True)
            residual = self.local_projection(search_map) * similarity.to(search_map.dtype)
            result = search_map + torch.tanh(self.local_scale) * residual
        if not self.structured_fusion:
            return result
        if target_query is None or target_query.shape != (search_map.shape[0], search_map.shape[1]):
            raise ValueError('Structured search fusion requires a pooled target query')
        target_similarity = (normalized * F.normalize(target_query.float(), dim=1)
                             [:, :, None, None]).sum(1, keepdim=True)
        target_residual = search_map * self.target_match_weight[None, :, None, None]
        return result + (0.1 * torch.tanh(self.target_match_scale) *
                         target_similarity.to(search_map.dtype) * target_residual)
