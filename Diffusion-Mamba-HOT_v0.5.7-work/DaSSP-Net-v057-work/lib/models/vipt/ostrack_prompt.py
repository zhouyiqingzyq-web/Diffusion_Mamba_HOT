"""
Basic ViPT model.
"""
import math
import os
from copy import deepcopy
from typing import List
from timm.models.layers import to_2tuple
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from torch.nn.modules.transformer import _get_clones
from lib.models.layers.head import build_box_head
from lib.models.vipt.vit_ce_prompt_all import vit_base_patch16_224_ce_prompt_all
from lib.models.vipt.gmmt import ConditionalFeatureDiffusion
from lib.models.vipt.gmmt_target import TargetAwareFeatureGenerator, bbox_mask
from lib.models.vipt.legacy_temporal_context import TemporalTargetContext, SpatioSpectralTemporalContext
from lib.models.vipt.target_query import FirstFrameTargetTokens, LearnedTrackQuery, LayerwiseSpectralQuery
from lib.models.vipt.semantic_anchor import FixedSemanticAnchor
from lib.models.vipt.dm_hot_wrapper import DMHotWrapper
from lib.utils.box_ops import box_xyxy_to_cxcywh
from lib.utils.heapmap_utils import generate_heatmap


def _report_incompatible(prefix, missing_keys, unexpected_keys):
    """Compact, auditable report for strict=False checkpoint loading."""
    missing_keys = list(missing_keys)
    unexpected_keys = list(unexpected_keys)
    added_prefixes = ('dm_hot.', 'backbone.cs_mamba.')
    unexpected_new = [k for k in unexpected_keys if k.startswith(added_prefixes)]
    missing_non_new = [k for k in missing_keys if not k.startswith(added_prefixes)]
    print(f'{prefix}: missing={len(missing_keys)}, unexpected={len(unexpected_keys)}', flush=True)
    if missing_non_new:
        print(f'{prefix}: missing non-new keys (first 8): {missing_non_new[:8]}', flush=True)
    if unexpected_keys:
        print(f'{prefix}: unexpected keys (first 8): {unexpected_keys[:8]}', flush=True)
    if unexpected_new:
        print(f'{prefix}: new-module unexpected keys accepted: {unexpected_new[:8]}', flush=True)


class ViPTrack(nn.Module):
    """ This is the base class for ViPTrack """

    def __init__(self, transformer, box_head, aux_loss=False, head_type="CORNER", gmmt=None,
                 use_spectral_condition=True, gmmt_training_mode="noise_loss",
                 gmmt_condition_level="early", gmmt_rgb_only_condition=False,
                 temporal_mode="none", temporal_num_tokens=4,
                 train_from_scratch=False, direct_backbone_query=False,
                 checkpoint_backbone=False, prototype_momentum=0.1,
                 semantic_enabled=False, semantic_text_dim=2048,
                 semantic_token_priors=False, semantic_query_stages=(2, 5, 8, 11),
                 semantic_structured_fusion=False, semantic_serial_fusion=False,
                 semantic_serial_width=256, semantic_serial_depth=2,
                 semantic_dynamic_qwen=False, semantic_offline_frame_visual=False,
                 mamba_cfg=None, diffusion_cfg=None, hivit_cfg=None,
                 prev_search_cfg=None, hybrid_cfg=None, anti_overfit_cfg=None,
                 temporal_interact_cfg=None):
        """ Initializes the model.
        Parameters:
            transformer: torch module of the transformer architecture.
            aux_loss: True if auxiliary decoding losses (loss at each decoder layer) are to be used.
        """
        super().__init__()
        self.backbone = transformer
        self.box_head = box_head
        self.dm_hot = DMHotWrapper(box_head.conv1_ctr[0].in_channels,
                                   None, diffusion_cfg, hivit_cfg, prev_search_cfg,
                                   hybrid_cfg, anti_overfit_cfg,
                                   temporal_interact_cfg)
        self._prev_score_map = None
        self.gmmt = gmmt
        self.train_from_scratch = bool(train_from_scratch)
        self.direct_backbone_query = bool(direct_backbone_query)
        self.checkpoint_backbone = bool(checkpoint_backbone)
        self.use_spectral_condition = use_spectral_condition
        self.gmmt_training_mode = gmmt_training_mode
        if gmmt_condition_level not in ("early", "late"):
            raise ValueError(f"Unsupported GMMT condition level: {gmmt_condition_level}")
        self.gmmt_condition_level = gmmt_condition_level
        if gmmt_rgb_only_condition and (not isinstance(gmmt, TargetAwareFeatureGenerator)
                                        or use_spectral_condition):
            raise ValueError("RGB-only conditions require target-aware GMMT and no spectral condition")
        self.gmmt_rgb_only_condition = gmmt_rgb_only_condition
        if temporal_mode == 'multi_template':
            raise ValueError('The legacy multi_template mode is retired; use first_template_query')
        if temporal_mode not in ("none", "first_only", "history", "history_state", "spatiotemporal",
                                 "first_template_query", "learned_query_serial_tmoe",
                                 "layerwise_spectral_query"):
            raise ValueError(f"Unsupported temporal mode: {temporal_mode}")
        if temporal_mode != "none" and gmmt is not None and not isinstance(gmmt, TargetAwareFeatureGenerator):
            raise ValueError("Temporal context requires target-aware GMMT")
        if temporal_mode not in ('none', 'first_template_query', 'learned_query_serial_tmoe',
                                 'layerwise_spectral_query') and gmmt is None:
            raise ValueError('Only direct-query modes support the direct ViPT head')
        self.temporal_mode = temporal_mode
        self.target_query = (
            FirstFrameTargetTokens(box_head.conv1_ctr[0].in_channels, temporal_num_tokens)
            if temporal_mode == 'first_template_query' else
            LearnedTrackQuery(box_head.conv1_ctr[0].in_channels, temporal_num_tokens)
            if temporal_mode == 'learned_query_serial_tmoe' else
            LayerwiseSpectralQuery(box_head.conv1_ctr[0].in_channels,
                                   temporal_num_tokens, len(transformer.blocks),
                                   prototype_momentum)
            if temporal_mode == 'layerwise_spectral_query' else None)
        if semantic_enabled and temporal_mode != 'layerwise_spectral_query':
            raise ValueError('Fixed Qwen anchor requires layerwise spectral query mode')
        self.semantic_anchor = (FixedSemanticAnchor(semantic_text_dim,
                                box_head.conv1_ctr[0].in_channels,
                                token_mode=semantic_token_priors,
                                query_stages=semantic_query_stages,
                                structured_fusion=semantic_structured_fusion,
                                serial_fusion=semantic_serial_fusion,
                                serial_width=semantic_serial_width,
                                serial_depth=semantic_serial_depth,
                                dynamic_qwen=semantic_dynamic_qwen,
                                offline_frame_visual=semantic_offline_frame_visual)
                                if semantic_enabled else None)
        if temporal_mode == "spatiotemporal":
            self.temporal_context = SpatioSpectralTemporalContext(
                gmmt.rgb_matcher.project[0].out_channels,
                box_head.conv1_ctr[0].in_channels, temporal_num_tokens)
        elif temporal_mode in ("history", "history_state"):
            self.temporal_context = TemporalTargetContext(
                gmmt.rgb_matcher.project[0].out_channels,
                box_head.conv1_ctr[0].in_channels,
                use_state=temporal_mode == "history_state")
        else:
            self.temporal_context = None
        if gmmt is not None and gmmt_training_mode not in (
                "noise_loss", "terminal_x0", "target_reference", "target_residual"):
            raise ValueError(f"Unsupported GMMT training mode: {gmmt_training_mode}")
        self.gmmt_head = deepcopy(box_head) if gmmt is not None else None

        self.aux_loss = aux_loss
        self.head_type = head_type
        if head_type == "CORNER" or head_type == "CENTER":
            self.feat_sz_s = int(box_head.feat_sz)
            self.feat_len_s = int(box_head.feat_sz ** 2)

        if self.aux_loss:
            self.box_head = _get_clones(self.box_head, 6)

    def forward(self, template: torch.Tensor,
                search: torch.Tensor,
                ce_template_mask=None,
                ce_keep_rate=None,
                return_last_attn=False,
                train_data_type="",
                template_bbox=None,
                search_bbox=None,
                search_target_present=None,
                tracking_only=False,
                sample_ensemble=1,
                history_template=None,
                history_bbox=None,
                history_quality=None,
                state_token=None,
                state_tokens=None,
                memory_tokens=None,
                return_generated_feature=False,
                infer_for_context=False,
                history_guard=False,
                auxiliary_tokens=None,
                first_tokens=None,
                layer_states=None,
                layer_anchors=None,
                fixed_prototype=None,
                spectral_prototype=None,
                dynamic_template=None,
                semantic_text=None,
                semantic_gate=None,
                semantic_prior=None,
                semantic_padding=None,
                semantic_dynamic_prior=None,
                semantic_dynamic_padding=None,
                prev_score_map=None,
                prev_search_tokens=None,
                ):
        if prev_score_map is not None:
            self._prev_score_map = prev_score_map
        if sample_ensemble < 1:
            raise ValueError("sample_ensemble must be positive")
        if self.gmmt is not None and self.head_type != "CENTER":
            raise ValueError("GMMT currently requires the CENTER tracking head")
        if self.temporal_mode == 'layerwise_spectral_query':
            if (self.gmmt is not None or history_template is not None or
                    history_bbox is not None or history_quality is not None or
                    state_token is not None or state_tokens is not None or
                    memory_tokens is not None or auxiliary_tokens is not None or
                    first_tokens is not None or history_guard or tracking_only or
                    return_generated_feature or sample_ensemble != 1):
                raise ValueError('Layerwise spectral query uses no confidence, '
                                 'legacy history, or alternative prediction head')
            return self._forward_layerwise_query(
                template, search, ce_template_mask, ce_keep_rate,
                return_last_attn, train_data_type, layer_states, layer_anchors,
                fixed_prototype, spectral_prototype, dynamic_template,
                semantic_text, semantic_gate, semantic_prior, semantic_padding,
                semantic_dynamic_prior, semantic_dynamic_padding)
        if self.temporal_mode in ('first_template_query', 'learned_query_serial_tmoe'):
            if history_template is not None or history_bbox is not None or history_quality is not None:
                raise ValueError('First-template query tracking does not accept image history')
            if auxiliary_tokens is not None or memory_tokens is not None:
                raise ValueError('First-template query tracking uses no auxiliary templates or ViT memory')
            if return_generated_feature or tracking_only or sample_ensemble != 1:
                raise ValueError('First-template query tracking uses the original ViPT head only')
            if self.temporal_mode == 'learned_query_serial_tmoe' and first_tokens is not None:
                raise ValueError('Learned query does not use a first-frame token anchor')
            return self._forward_direct_query(
                template, search, first_tokens, state_tokens,
                ce_template_mask, ce_keep_rate, return_last_attn, train_data_type)
        x, aux_dict = self.backbone(z=template, x=search,
                                    ce_template_mask=ce_template_mask,
                                    ce_keep_rate=ce_keep_rate,
                                    return_last_attn=return_last_attn,
                                    train_data_type=train_data_type,
                                    return_modal_features=(self.gmmt is not None and
                                                           not self.gmmt_rgb_only_condition),
                                    state_tokens=state_tokens,
                                    memory_tokens=memory_tokens,
                                    query_tokens=None,
                                    prev_search_tokens=prev_search_tokens)

        # Forward head
        feat_last = x
        if isinstance(x, list):
            feat_last = x[-1]
        feat_last, fusion_aux = self._enhance_search_tokens(
            feat_last, search, prev_search_tokens)
        if self.gmmt is None:
            fused = self.search_feature_map(feat_last)
            out = self.forward_head_map(
                fused, self.box_head,
                gt_score_map=self._score_target(search_bbox, search_target_present)
                if self.training and self.dm_hot.diffusion is not None else None,
                prev_score_map=prev_score_map,
                spectral_condition=fusion_aux.get('feat_spec'),
                temporal_condition=fusion_aux.get('feat_sst', fusion_aux.get('temporal_tokens')),
                mem_state=fusion_aux.get('mem_state'))
            out.update(fusion_aux)
            for level_prefix in ('', 'late_'):
                for feature_name in ('rgb_search_feature', 'spectral_search_feature',
                                     'rgb_template_feature', 'spectral_template_feature'):
                    aux_dict.pop(level_prefix + feature_name, None)
        else:
            fused = self.search_feature_map(feat_last)
            condition_aux = (self.rgb_only_modal_features(
                template, search, ce_template_mask, ce_keep_rate,
                return_last_attn, train_data_type)
                if self.gmmt_rgb_only_condition else aux_dict)
            prefix = "late_" if self.gmmt_condition_level == "late" else ""
            rgb = condition_aux.pop(prefix + "rgb_search_feature")
            spectral = condition_aux.pop(prefix + "spectral_search_feature")
            guard_output = None
            if isinstance(self.gmmt, TargetAwareFeatureGenerator):
                rgb_template = condition_aux.pop(prefix + "rgb_template_feature")
                spectral_template = condition_aux.pop(prefix + "spectral_template_feature")
                if not self.use_spectral_condition:
                    spectral = torch.zeros_like(spectral)
                    spectral_template = torch.zeros_like(spectral_template)
                if template_bbox is None:
                    raise ValueError("Target-aware GMMT requires the first-frame template box")
                # The late TMoE blocks must receive tracking gradients through
                # both modal conditions. Earlier frozen models keep their old path.
                modal_inputs = ((rgb_template, rgb, spectral_template, spectral)
                                if self.temporal_mode in ("spatiotemporal", "multi_template") else
                                (rgb_template.detach(), rgb.detach(),
                                 spectral_template.detach(), spectral.detach()))
                rgb_condition, spectral_condition, reference = self.gmmt.condition_features(
                    *modal_inputs, template_bbox,
                    strict_rgb_only=self.gmmt_rgb_only_condition)
                if history_guard and history_template is not None and not self.training:
                    # Keep the same diffusion noise for both candidates without
                    # advancing the global RNG twice.
                    with torch.random.fork_rng(devices=[rgb.device.index] if rgb.is_cuda else []):
                        first_generated = self.gmmt.sample(
                            rgb_condition, spectral_condition, reference,
                            ensemble_size=sample_ensemble)
                    guard_output = self.forward_head_map(first_generated, self.gmmt_head)
                if self.temporal_context is not None and history_template is not None:
                    if history_bbox is None:
                        raise ValueError("A history template needs its predicted crop box")
                    with torch.no_grad():
                        _, history_aux = self.backbone(
                            z=history_template, x=search,
                            ce_template_mask=None, ce_keep_rate=ce_keep_rate,
                            train_data_type=train_data_type, return_modal_features=True,
                            state_tokens=state_tokens if self.temporal_mode == "spatiotemporal" else None)
                    history_mask = bbox_mask(history_bbox, rgb_template.shape[-1],
                                             minimum_width=2)
                    history_search_rgb = (history_aux[prefix + "rgb_search_feature"].detach()
                                          if self.temporal_mode == "spatiotemporal" else rgb.detach())
                    history_search_spectral = (
                        history_aux[prefix + "spectral_search_feature"].detach()
                        if self.temporal_mode == "spatiotemporal" else spectral.detach())
                    history_rgb = self.gmmt.rgb_matcher(
                        history_aux[prefix + "rgb_template_feature"].detach(),
                        history_search_rgb, history_mask)
                    history_spectral = (torch.zeros_like(history_rgb) if
                        (self.gmmt_rgb_only_condition or not self.use_spectral_condition) else
                        self.gmmt.spectral_matcher(
                            history_aux[prefix + "spectral_template_feature"].detach(),
                            history_search_spectral, history_mask))
                    if history_quality is None:
                        history_quality = rgb_condition.new_ones(rgb_condition.shape[0])
                    blended = self.temporal_context.blend(
                        rgb_condition, spectral_condition, history_rgb,
                        history_spectral, history_quality)
                    if self.temporal_mode == "spatiotemporal":
                        rgb_condition, spectral_condition, history_reliability = blended
                    else:
                        rgb_condition, spectral_condition = blended
                    reference = self.gmmt.reference(torch.cat((rgb_condition, spectral_condition), 1))
                if self.training and not infer_for_context:
                    if search_bbox is None:
                        raise ValueError("Target-aware GMMT training requires the search box for losses")
                    if tracking_only:
                        generated = self.gmmt.training_feature_only(
                            rgb_condition, spectral_condition, reference)
                        generation_loss, parts = None, {}
                    else:
                        generated, generation_loss, parts = self.gmmt.training_step_target(
                            fused.detach(), rgb_condition, spectral_condition, reference,
                            search_bbox, foreground_valid=search_target_present)
                else:
                    generated = self.gmmt.sample(rgb_condition, spectral_condition, reference,
                                                 ensemble_size=sample_ensemble)
            else:
                condition_aux.pop(prefix + "rgb_template_feature", None)
                condition_aux.pop(prefix + "spectral_template_feature", None)
                if not self.use_spectral_condition:
                    spectral = torch.zeros_like(spectral)
                if self.training:
                    if self.gmmt_training_mode == "terminal_x0":
                        generated, generation_loss, terminal_mse, random_mse = self.gmmt.training_step_terminal_x0(
                            fused.detach(), rgb.detach(), spectral.detach())
                    else:
                        generated, generation_loss = self.gmmt.training_step(
                            fused.detach(), rgb.detach(), spectral.detach())
                else:
                    if sample_ensemble != 1:
                        raise ValueError("Sample ensembles require target-aware GMMT")
                    generated = self.gmmt.sample(rgb, spectral)
            for level_prefix in ("", "late_"):
                for feature_name in ("rgb_search_feature", "spectral_search_feature",
                                     "rgb_template_feature", "spectral_template_feature"):
                    aux_dict.pop(level_prefix + feature_name, None)
            if self.temporal_context is not None:
                generated = self.temporal_context.weight_search(
                    generated, state_tokens if self.temporal_mode in ("spatiotemporal", "multi_template")
                    else state_token)
            out = self.forward_head_map(generated, self.gmmt_head)
            out.update(fusion_aux)
            if self.temporal_mode == "spatiotemporal" and history_template is not None:
                out['temporal_reliability'] = history_reliability
            if guard_output is not None:
                out.update({"first_only_" + key: value for key, value in guard_output.items()})
            if return_generated_feature:
                out["generated_feature"] = generated
                if self.temporal_mode in ("spatiotemporal", "multi_template"):
                    out['state_template_rgb'] = rgb_template
                    out['state_template_spectral'] = spectral_template
                    out['state_search_rgb'] = rgb
                    out['state_search_spectral'] = spectral
            if self.training and not infer_for_context and generation_loss is not None:
                if isinstance(self.gmmt, TargetAwareFeatureGenerator):
                    with torch.no_grad():
                        teacher_score = self.box_head(fused.detach())[0]
                    if search_target_present is None:
                        score_loss = F.mse_loss(out["score_map"], teacher_score)
                    else:
                        valid = search_target_present.reshape(-1).bool()
                        score_loss = (F.mse_loss(out["score_map"][valid],
                                                 teacher_score[valid]) if bool(valid.any())
                                      else out["score_map"].sum() * 0)
                    generation_loss = generation_loss + 0.2 * score_loss
                    out["gmmt_score_mse"] = score_loss
                    for name, value in parts.items():
                        out[f"gmmt_{name}"] = value
                out["gmmt_loss"] = generation_loss
                if self.gmmt_training_mode == "terminal_x0":
                    out["gmmt_terminal_mse"] = terminal_mse
                    out["gmmt_random_mse"] = random_mse

        out.update(aux_dict)
        out['backbone_feat'] = x
        return out

    def _enhance_search_tokens(self, cat_feature, search, prev_search_tokens=None):
        """Apply optional bypasses to search tokens after the frozen backbone."""
        if not any((self.dm_hot.hivit_prior is not None,
                    self.dm_hot.prev_search is not None,
                    self.dm_hot.temporal_interact is not None,
                    self.dm_hot.hybrid is not None)):
            return cat_feature, {}
        search_tokens = cat_feature[:, -self.feat_len_s:]
        template_tokens = cat_feature[:, :-self.feat_len_s]
        hsi = search[:, 3:] if search.shape[1] > 3 else search
        enhanced, aux = self.dm_hot.enhance_backbone_tokens(
            search_tokens, hsi, prev_search_tokens,
            anchor_tokens=template_tokens,
            temporal_tokens=prev_search_tokens,
            layer_index=len(self.backbone.blocks) - 1)
        return torch.cat((cat_feature[:, :-self.feat_len_s], enhanced), dim=1), aux

    def rgb_only_modal_features(self, template, search, ce_template_mask,
                                ce_keep_rate, return_last_attn, train_data_type):
        """Get condition features without any HSI pixels; keep full-HSI F0 as target."""
        if not self.gmmt_rgb_only_condition:
            raise ValueError("RGB-only backbone pass is disabled")
        template_rgb_only = template.detach().clone()
        search_rgb_only = search.detach().clone()
        template_rgb_only[:, 3:] = 0
        search_rgb_only[:, 3:] = 0
        with torch.no_grad():
            _, modal_features = self.backbone(
                z=template_rgb_only, x=search_rgb_only,
                ce_template_mask=ce_template_mask, ce_keep_rate=ce_keep_rate,
                return_last_attn=return_last_attn,
                train_data_type=train_data_type, return_modal_features=True)
        return modal_features

    def train(self, mode=True):
        super().train(mode)
        if self.gmmt is not None and not self.train_from_scratch:
            self.backbone.eval()
            self.box_head.eval()
        return self

    def _forward_direct_query(self, template, search, first_tokens, query_tokens,
                                      ce_template_mask, ce_keep_rate,
                                      return_last_attn, train_data_type):
        """DaSSP template/search backbone and box head with a propagated query."""
        if not self.direct_backbone_query or not self.backbone.query_in_backbone:
            raise ValueError('First-template query tracking needs direct backbone transfer')
        if query_tokens is None:
            raise ValueError('Direct tracking needs a query for every search frame')
        condition = (self.target_query.conditioning_tokens(first_tokens, query_tokens)
                     if self.temporal_mode == 'first_template_query' else None)
        def encode(z, x, anchor_and_query, query):
            return self.backbone(
                z=z, x=x, ce_template_mask=ce_template_mask,
                ce_keep_rate=ce_keep_rate, return_last_attn=return_last_attn,
                train_data_type=train_data_type, state_tokens=anchor_and_query,
                query_tokens=query)

        if self.checkpoint_backbone and self.training and torch.is_grad_enabled():
            def checkpoint_encode(z, x, anchor_and_query, query):
                features, aux = encode(z, x, anchor_and_query, query)
                return features, aux['backbone_query_tokens']

            features, output_query = checkpoint(
                checkpoint_encode, template, search, condition, query_tokens,
                use_reentrant=False)
            aux = {'backbone_query_tokens': output_query}
        else:
            features, aux = encode(template, search, condition, query_tokens)
        last = features[-1] if isinstance(features, list) else features
        prediction = self.forward_head_map(self.search_feature_map(last), self.box_head)
        prediction.update(aux)
        prediction['backbone_feat'] = features
        return prediction

    def _forward_layerwise_query(self, template, search, ce_template_mask,
                                 ce_keep_rate, return_last_attn, train_data_type,
                                 states, anchors, fixed_prototype, prototype,
                                 dynamic_template, semantic_text, semantic_gate,
                                 semantic_prior, semantic_padding,
                                 semantic_dynamic_prior, semantic_dynamic_padding):
        if any(value is None for value in (
                states, anchors, fixed_prototype, prototype)):
            raise ValueError('Layerwise tracking requires initialized first-frame state')
        if states.shape != anchors.shape or states.shape[1] != len(self.backbone.blocks):
            raise ValueError('Per-stage query state and anchors must match all ViT stages')
        if self.semantic_anchor is not None:
            if semantic_text is None or semantic_gate is None:
                raise ValueError('Semantic checkpoint requires its first-frame text and HSI gate')
            template = self.semantic_anchor.apply_bands(template, semantic_gate)
            search = self.semantic_anchor.apply_bands(search, semantic_gate)
            if dynamic_template is not None:
                dynamic_template = self.semantic_anchor.apply_bands(dynamic_template, semantic_gate)
            if (semantic_dynamic_prior is not None and
                    not (self.semantic_anchor.dynamic_qwen or
                         self.semantic_anchor.offline_frame_visual)):
                raise ValueError('Frame prior supplied to a fixed-only checkpoint')
            if semantic_dynamic_prior is None and semantic_dynamic_padding is not None:
                raise ValueError('Dynamic Qwen padding without tokens')
        elif semantic_text is not None or semantic_gate is not None:
            raise ValueError('Semantic input supplied to a non-semantic checkpoint')

        def encode(z, x, memory, fixed, current, dynamic):
            dynamic_tokens = None
            if dynamic is not None:
                rgb, hsi = self.backbone.first_template_modal_features(dynamic)
                dynamic_tokens = (rgb + hsi).flatten(2).transpose(1, 2)
                dynamic_tokens = dynamic_tokens + self.backbone.pos_embed_z
            return self.backbone(
                z=z, x=x, ce_template_mask=ce_template_mask,
                ce_keep_rate=ce_keep_rate, return_last_attn=return_last_attn,
                train_data_type=train_data_type,
                layerwise_query=self.target_query, layer_states=memory,
                layer_anchors=anchors, dynamic_tokens=dynamic_tokens,
                spectral_prototype=(fixed if self.semantic_anchor is not None and
                                    self.semantic_anchor.structured_fusion else
                                    F.normalize(fixed + current, dim=-1)),
                semantic_fixed_prototype=fixed,
                semantic_online_prototype=(current if self.semantic_anchor is not None and
                                           self.semantic_anchor.structured_fusion else None),
                semantic_adapter=(self.semantic_anchor if self.semantic_anchor is not None
                                  and self.semantic_anchor.token_mode else None),
                semantic_prior=semantic_prior, semantic_padding=semantic_padding,
                semantic_dynamic_prior=semantic_dynamic_prior,
                semantic_dynamic_padding=semantic_dynamic_padding)

        if self.checkpoint_backbone and self.training and torch.is_grad_enabled():
            def checkpoint_encode(z, x, memory, fixed, current, dynamic):
                features, aux = encode(z, x, memory, fixed, current, dynamic)
                return (features, aux['layer_query_states'],
                        aux['spectral_candidate'])
            features, stage_states, candidate = checkpoint(
                checkpoint_encode, template, search, states,
                fixed_prototype, prototype, dynamic_template,
                use_reentrant=False)
            aux = {'layer_query_states': stage_states,
                   'spectral_candidate': candidate}
        else:
            features, aux = encode(template, search, states,
                                   fixed_prototype, prototype, dynamic_template)
        last = features[-1] if isinstance(features, list) else features
        search_map = self.search_feature_map(last)
        if self.semantic_anchor is not None:
            target_query = (aux['layer_query_states'][:, -1].mean(1)
                            if self.semantic_anchor.structured_fusion else None)
            search_map = self.semantic_anchor.condition_search(
                search_map, semantic_text, target_query)
        prediction = self.forward_head_map(search_map, self.box_head)
        prediction.update(aux)
        return prediction

    def search_feature_map(self, cat_feature):
        search = cat_feature[:, -self.feat_len_s:]
        return search.transpose(1, 2).contiguous().view(-1, search.shape[-1], self.feat_sz_s, self.feat_sz_s)

    def _score_target(self, search_bbox, present=None):
        if search_bbox is None:
            raise ValueError('Enabled score diffusion needs search_bbox during training')
        boxes = search_bbox.reshape(-1, 4).detach().clone()
        if present is not None:
            boxes[~present.reshape(-1).bool()] = boxes.new_tensor(
                [0.495, 0.495, 0.01, 0.01])
        target = generate_heatmap(boxes.unsqueeze(0),
                                  self.feat_sz_s * self.box_head.stride,
                                  self.box_head.stride)[0].unsqueeze(1)
        if present is not None:
            target[~present.reshape(-1).bool()] = 0
        return target

    def forward_head_map(self, feature_map, head, gt_score_map=None,
                         prev_score_map=None, spectral_condition=None,
                         temporal_condition=None, mem_state=None):
        score_map, boxes, size_map, offset_map = head(feature_map)
        out = {"pred_boxes": boxes.view(feature_map.shape[0], 1, 4),
               "score_map": score_map, "size_map": size_map, "offset_map": offset_map}
        if self.dm_hot.diffusion is not None:
            refined = self.dm_hot.refine_score_map(
                feature_map, score_map, gt_score_map=gt_score_map,
                prev_score_map=(prev_score_map if prev_score_map is not None else self._prev_score_map),
                spectral_condition=spectral_condition,
                temporal_condition=temporal_condition,
                mem_state=mem_state)
            out['score_map'] = refined['score_map_ctr']
            if 'loss_diff' in refined:
                out['loss_diff'] = refined['loss_diff']
            if not self.training:
                out['pred_boxes'] = head.cal_bbox(
                    out['score_map'], size_map, offset_map).view(feature_map.shape[0], 1, 4)
                self._prev_score_map = out['score_map'].detach()
        return out

    def reset_temporal_state(self):
        self.dm_hot.reset_temporal_state()
        self._prev_score_map = None
        if getattr(self.backbone, 'cs_mamba', None) is not None:
            self.backbone.cs_mamba.reset_temporal_state()

    def forward_head(self, cat_feature, gt_score_map=None):
        """
        cat_feature: output embeddings of the backbone, it can be (HW1+HW2, B, C) or (HW2, B, C)
        """
        enc_opt = cat_feature[:, -self.feat_len_s:]  # encoder output for the search region (B, HW, C)
        opt = (enc_opt.unsqueeze(-1)).permute((0, 3, 2, 1)).contiguous()
        bs, Nq, C, HW = opt.size()
        opt_feat = opt.view(-1, C, self.feat_sz_s, self.feat_sz_s)

        if self.head_type == "CORNER":
            # run the corner head
            pred_box, score_map = self.box_head(opt_feat, True)
            outputs_coord = box_xyxy_to_cxcywh(pred_box)
            outputs_coord_new = outputs_coord.view(bs, Nq, 4)
            out = {'pred_boxes': outputs_coord_new,
                   'score_map': score_map,
                   }
            return out

        elif self.head_type == "CENTER":
            # run the center head
            score_map_ctr, bbox, size_map, offset_map = self.box_head(opt_feat, gt_score_map)
            # outputs_coord = box_xyxy_to_cxcywh(bbox)
            outputs_coord = bbox
            outputs_coord_new = outputs_coord.view(bs, Nq, 4)
            out = {'pred_boxes': outputs_coord_new,
                   'score_map': score_map_ctr,
                   'size_map': size_map,
                   'offset_map': offset_map}
            return out
        else:
            raise NotImplementedError


def build_viptrack(cfg, training=True):
    current_dir = os.path.dirname(os.path.abspath(__file__))  # This is your Project Root
    pretrained_path = os.path.join(current_dir, '../../../pretrained_models')  # use pretrained OSTrack as initialization
    if cfg.MODEL.PRETRAIN_FILE and ('OSTrack' not in cfg.MODEL.PRETRAIN_FILE) and ('ViPT' not in cfg.MODEL.PRETRAIN_FILE) and training:
        pretrained = os.path.join(pretrained_path, cfg.MODEL.PRETRAIN_FILE)
    else:
        pretrained = ''

    if cfg.MODEL.BACKBONE.TYPE == 'vit_base_patch16_224_prompt':
        backbone = vit_base_patch16_224_prompt(pretrained, drop_path_rate=cfg.TRAIN.DROP_PATH_RATE,
                                               search_size=to_2tuple(cfg.DATA.SEARCH.SIZE),
                                               template_size=to_2tuple(cfg.DATA.TEMPLATE.SIZE),
                                               new_patch_size=cfg.MODEL.BACKBONE.STRIDE,
                                               prompt_type=cfg.TRAIN.PROMPT.TYPE
                                               )
        hidden_dim = backbone.embed_dim
        patch_start_index = 1

    elif cfg.MODEL.BACKBONE.TYPE == 'vit_base_patch16_224_ce_prompt_vis':
        backbone = vit_base_patch16_224_ce_prompt_vis(pretrained, drop_path_rate=cfg.TRAIN.DROP_PATH_RATE,
                                           ce_loc=cfg.MODEL.BACKBONE.CE_LOC,
                                           ce_keep_ratio=cfg.MODEL.BACKBONE.CE_KEEP_RATIO,
                                           search_size=to_2tuple(cfg.DATA.SEARCH.SIZE),
                                           template_size=to_2tuple(cfg.DATA.TEMPLATE.SIZE),
                                           new_patch_size=cfg.MODEL.BACKBONE.STRIDE,
                                           prompt_type=cfg.TRAIN.PROMPT.TYPE
                                           )
        hidden_dim = backbone.embed_dim
        patch_start_index = 1

    elif cfg.MODEL.BACKBONE.TYPE == 'vit_base_patch16_224_ce_prompt_nir':
        backbone = vit_base_patch16_224_ce_prompt_nir(pretrained, drop_path_rate=cfg.TRAIN.DROP_PATH_RATE,
                                           ce_loc=cfg.MODEL.BACKBONE.CE_LOC,
                                           ce_keep_ratio=cfg.MODEL.BACKBONE.CE_KEEP_RATIO,
                                           search_size=to_2tuple(cfg.DATA.SEARCH.SIZE),
                                           template_size=to_2tuple(cfg.DATA.TEMPLATE.SIZE),
                                           new_patch_size=cfg.MODEL.BACKBONE.STRIDE,
                                           prompt_type=cfg.TRAIN.PROMPT.TYPE
                                           )
        hidden_dim = backbone.embed_dim
        patch_start_index = 1
    
    elif cfg.MODEL.BACKBONE.TYPE == 'vit_base_patch16_224_ce_prompt_rednir':
        backbone = vit_base_patch16_224_ce_prompt_rednir(pretrained, drop_path_rate=cfg.TRAIN.DROP_PATH_RATE,
                                           ce_loc=cfg.MODEL.BACKBONE.CE_LOC,
                                           ce_keep_ratio=cfg.MODEL.BACKBONE.CE_KEEP_RATIO,
                                           search_size=to_2tuple(cfg.DATA.SEARCH.SIZE),
                                           template_size=to_2tuple(cfg.DATA.TEMPLATE.SIZE),
                                           new_patch_size=cfg.MODEL.BACKBONE.STRIDE,
                                           prompt_type=cfg.TRAIN.PROMPT.TYPE
                                           )
        hidden_dim = backbone.embed_dim
        patch_start_index = 1

    elif cfg.MODEL.BACKBONE.TYPE == 'vit_base_patch16_224_ce_prompt_all':
        backbone = vit_base_patch16_224_ce_prompt_all(pretrained, drop_path_rate=cfg.TRAIN.DROP_PATH_RATE,
                                                         ce_loc=cfg.MODEL.BACKBONE.CE_LOC,
                                                         ce_keep_ratio=cfg.MODEL.BACKBONE.CE_KEEP_RATIO,
                                                         search_size=to_2tuple(cfg.DATA.SEARCH.SIZE),
                                                         template_size=to_2tuple(cfg.DATA.TEMPLATE.SIZE),
                                                         new_patch_size=cfg.MODEL.BACKBONE.STRIDE,
                                                         prompt_type=cfg.TRAIN.PROMPT.TYPE,
                                                         mamba_enable=getattr(cfg.MODEL.MAMBA, 'ENABLE', False),
                                                         mamba_depth=getattr(cfg.MODEL.MAMBA, 'DEPTH', 2),
                                                         mamba_d_state=getattr(cfg.MODEL.MAMBA, 'D_STATE', 16),
                                                         mamba_scan_mode=getattr(cfg.MODEL.MAMBA, 'SCAN_MODE', 'bidir'),
                                                         mamba_use_temporal_state=getattr(cfg.MODEL.MAMBA, 'USE_TEMPORAL_STATE', False)
                                                         )
        hidden_dim = backbone.embed_dim
        patch_start_index = 1

    else:
        raise NotImplementedError
    """For prompt no need, because we have OSTrack as initialization"""
    # backbone.finetune_track(cfg=cfg, patch_start_index=patch_start_index)

    box_head = build_box_head(cfg, hidden_dim)

    gmmt_enabled = cfg.MODEL.GMMT.ENABLED
    query_transfer = getattr(cfg.MODEL.TEMPORAL, 'QUERY_TRANSFER', 'predicted_update')
    image_template_mode = getattr(cfg.MODEL.TEMPORAL, 'IMAGE_TEMPLATE_MODE', 'sampled')
    if cfg.MODEL.TEMPORAL.MODE == 'multi_template':
        raise ValueError('The legacy multi_template mode is retired; use first_template_query')
    if image_template_mode not in ('sampled', 'first_only', 'fixed_dynamic'):
        raise ValueError(f'Unknown image template mode: {image_template_mode}')
    if image_template_mode == 'first_only' and (query_transfer != 'backbone_direct' or gmmt_enabled):
        raise ValueError('Static image templates require direct backbone-query tracking')
    if cfg.MODEL.TEMPORAL.MODE == 'first_template_query' and (
            not cfg.MODEL.TEMPORAL.PRESERVE_FIRST_TOKEN or
            image_template_mode != 'first_only' or
            cfg.DATA.TEMPLATE.NUMBER != 1 or
            cfg.DATA.SEARCH.NUMBER not in (2, 4) or gmmt_enabled):
        raise ValueError('First-template query mode needs one fixed image template, '
                         '2/4 searches, a fixed token anchor, and the direct ViPT head')
    layerwise_mode = cfg.MODEL.TEMPORAL.MODE == 'layerwise_spectral_query'
    serial_mode = cfg.MODEL.TEMPORAL.MODE in ('learned_query_serial_tmoe',
                                               'layerwise_spectral_query')
    if layerwise_mode and (
            image_template_mode != 'fixed_dynamic' or
            cfg.DATA.TEMPLATE.NUMBER != 1 or cfg.DATA.SEARCH.NUMBER != 4 or
            cfg.MODEL.TEMPORAL.NUM_TOKENS != 4 or gmmt_enabled or
            cfg.MODEL.TEMPORAL.PRESERVE_FIRST_TOKEN):
        raise ValueError('Layerwise spectral query requires 1+4 frames, four '
                         'target queries, fixed and dynamic templates, and no GMMT')
    if cfg.MODEL.TEMPORAL.MODE == 'learned_query_serial_tmoe' and (
            cfg.MODEL.TEMPORAL.PRESERVE_FIRST_TOKEN or
            image_template_mode != 'first_only' or
            cfg.DATA.TEMPLATE.NUMBER != 1 or
            cfg.DATA.SEARCH.NUMBER not in (2, 4) or
            cfg.MODEL.TEMPORAL.NUM_TOKENS != 1 or gmmt_enabled):
        raise ValueError('Learned serial query needs one learned token, one fixed '
                         'image template, 2/4 searches, and the direct ViPT head')
    placement = cfg.MODEL.TMOE.PLACEMENT
    if placement not in ('parallel_qkv_mlp', 'serial_after_block',
                         'inside_trainable_transformer'):
        raise ValueError(f'Unknown TMoE placement: {placement}')
    if serial_mode != (placement in ('serial_after_block',
                                    'inside_trainable_transformer')):
        raise ValueError('Learned query mode requires TMoE after each frozen block')
    trainable_transformer = bool(cfg.MODEL.TMOE.TRAINABLE_TRANSFORMER)
    if placement == 'inside_trainable_transformer' and not trainable_transformer:
        raise ValueError('TMoE inside a trainable Transformer requires that block')
    if trainable_transformer and (not serial_mode or not cfg.MODEL.TMOE.ENABLED):
        raise ValueError('Additional trainable DaSSP blocks require serial TMoE')
    if cfg.MODEL.TMOE.ENABLED:
        if serial_mode:
            if not cfg.MODEL.TMOE.ALL_LAYERS or cfg.MODEL.TMOE.LAST_LAYERS != len(backbone.blocks):
                raise ValueError('Serial TMoE must follow every frozen ViT block')
            backbone.enable_serial_tmoe(cfg.MODEL.TMOE.RANK,
                                        cfg.MODEL.TMOE.NUM_EXPERTS,
                                        cfg.MODEL.TMOE.ALPHA,
                                        trainable_transformer=trainable_transformer,
                                        integrate_tmoe=(placement == 'inside_trainable_transformer'))
            if layerwise_mode:
                if placement != 'inside_trainable_transformer' or not trainable_transformer:
                    raise ValueError('Layerwise attention requires integrated trainable TMoE blocks')
                backbone.enable_layerwise_query()
        else:
            if cfg.MODEL.TEMPORAL.MODE not in ('spatiotemporal', 'first_template_query') or \
                    cfg.MODEL.GMMT.CONDITION_LEVEL != 'late':
                raise ValueError('Spectral TMoE needs late modal features and temporal mode')
            backbone.enable_spectral_tmoe(
                cfg.MODEL.TMOE.LAST_LAYERS, cfg.MODEL.TMOE.RANK,
                cfg.MODEL.TMOE.NUM_EXPERTS, cfg.MODEL.TMOE.ALPHA,
                all_layers=cfg.MODEL.TMOE.ALL_LAYERS)
    backbone.query_in_backbone = bool(cfg.MODEL.TEMPORAL.QUERY_IN_BACKBONE)
    if query_transfer not in ('predicted_update', 'backbone_direct'):
        raise ValueError(f'Unknown temporal query transfer: {query_transfer}')
    if query_transfer == 'backbone_direct' and (
            not backbone.query_in_backbone or
            cfg.MODEL.TEMPORAL.MODE not in ('first_template_query', 'learned_query_serial_tmoe',
                                            'layerwise_spectral_query') or
            gmmt_enabled or cfg.MODEL.TEMPORAL.VIT_MEMORY):
        raise ValueError('Direct backbone query transfer requires a direct-query mode, '
                         'query-in-backbone, and no separate ViT memory')
    if backbone.query_in_backbone and (
            cfg.MODEL.TEMPORAL.MODE not in ('first_template_query', 'learned_query_serial_tmoe',
                                            'layerwise_spectral_query') or gmmt_enabled or
            not cfg.MODEL.TMOE.ALL_LAYERS):
        raise ValueError('Backbone query requires direct-query mode with all-layer TMoE')
    if not gmmt_enabled and (serial_mode or
                             cfg.MODEL.TEMPORAL.MODE == 'first_template_query'):
        if not cfg.MODEL.TMOE.ENABLED:
            raise ValueError('Direct-query tracking requires TMoE')
        if cfg.MODEL.HEAD.TYPE != 'CENTER':
            raise ValueError('Direct-query tracking requires the CENTER box head')
        if cfg.MODEL.TEMPORAL.VIT_MEMORY:
            raise ValueError('Direct-query tracking has no separate ViT memory')
    if gmmt_enabled and cfg.MODEL.HEAD.TYPE != "CENTER":
        raise ValueError("GMMT requires MODEL.HEAD.TYPE=CENTER")
    if gmmt_enabled and cfg.MODEL.GMMT.CONDITION_LEVEL == "late" and cfg.TRAIN.PROMPT.TYPE != "vipt_deep":
        raise ValueError("Late GMMT conditions require TRAIN.PROMPT.TYPE=vipt_deep")
    if gmmt_enabled and cfg.MODEL.GMMT.TRAINING_MODE.startswith("target_"):
        gmmt = TargetAwareFeatureGenerator(
            hidden_dim, cfg.MODEL.GMMT.CONDITION_CHANNELS, cfg.MODEL.GMMT.WIDTH,
            cfg.MODEL.GMMT.TIMESTEPS, cfg.MODEL.GMMT.SAMPLE_STEPS,
            mode=cfg.MODEL.GMMT.TRAINING_MODE.removeprefix("target_"))
    else:
        gmmt = (ConditionalFeatureDiffusion(hidden_dim, cfg.MODEL.GMMT.WIDTH,
                                            cfg.MODEL.GMMT.TIMESTEPS, cfg.MODEL.GMMT.SAMPLE_STEPS)
                if gmmt_enabled else None)
    model = ViPTrack(
        backbone,
        box_head,
        aux_loss=False,
        head_type=cfg.MODEL.HEAD.TYPE,
        gmmt=gmmt,
        use_spectral_condition=cfg.MODEL.GMMT.USE_SPECTRAL_CONDITION,
        gmmt_training_mode=cfg.MODEL.GMMT.TRAINING_MODE,
        gmmt_condition_level=cfg.MODEL.GMMT.CONDITION_LEVEL,
        gmmt_rgb_only_condition=cfg.MODEL.GMMT.RGB_ONLY_CONDITION,
        temporal_mode=cfg.MODEL.TEMPORAL.MODE,
        temporal_num_tokens=cfg.MODEL.TEMPORAL.NUM_TOKENS,
        train_from_scratch=getattr(cfg.MODEL, 'TRAIN_FROM_SCRATCH', False),
        direct_backbone_query=query_transfer == 'backbone_direct',
        checkpoint_backbone=getattr(cfg.TRAIN, 'BACKBONE_CHECKPOINT', False),
        prototype_momentum=getattr(cfg.MODEL.TEMPORAL, 'PROTOTYPE_MOMENTUM', 0.1),
        semantic_enabled=cfg.MODEL.SEMANTIC.ENABLED,
        semantic_text_dim=cfg.MODEL.SEMANTIC.TEXT_DIM,
        semantic_token_priors=cfg.MODEL.SEMANTIC.TOKEN_PRIORS,
        semantic_query_stages=cfg.MODEL.SEMANTIC.QUERY_STAGES,
        semantic_structured_fusion=cfg.MODEL.SEMANTIC.STRUCTURED_FUSION,
        semantic_serial_fusion=cfg.MODEL.SEMANTIC.SERIAL_FUSION,
        semantic_serial_width=cfg.MODEL.SEMANTIC.SERIAL_ADAPTER_WIDTH,
        semantic_serial_depth=cfg.MODEL.SEMANTIC.SERIAL_ADAPTER_DEPTH,
        semantic_dynamic_qwen=cfg.MODEL.SEMANTIC.DYNAMIC_QWEN,
        semantic_offline_frame_visual=cfg.MODEL.SEMANTIC.OFFLINE_FRAME_VISUAL,
        mamba_cfg=cfg.MODEL.MAMBA,
        diffusion_cfg=cfg.MODEL.DIFFUSION,
        hivit_cfg=cfg.MODEL.HIVIT_PRIOR,
        prev_search_cfg=cfg.MODEL.PREV_SEARCH_MEM,
        hybrid_cfg=cfg.MODEL.HYBRID_ADAPTER,
        anti_overfit_cfg=cfg.MODEL.ANTI_OVERFIT,
        temporal_interact_cfg=cfg.MODEL.TEMPORAL_INTERACT,
    )

    if training and getattr(cfg.MODEL, 'TRAIN_FROM_SCRATCH', False):
        if cfg.MODEL.GMMT.BASELINE_FILE or cfg.MODEL.GMMT.REFERENCE_FILE or \
                cfg.MODEL.GMMT.RESIDUAL_INIT_FILE or \
                cfg.MODEL.TEMPORAL.INIT_FILE:
            raise ValueError('Fresh runs use one initialization source, not staged checkpoint paths')
        warm_start = getattr(cfg.MODEL, 'WARM_START_FILE', '')
        resume_file = getattr(cfg.TRAIN, 'RESUME_FILE', '')
        # PRETRAIN_FILE records the original fresh-run initialization. A full
        # resume skips it below and restores model and optimizer together.
        if resume_file and warm_start:
            raise ValueError('A full training resume cannot also warm-start model weights')
        if not resume_file and bool(warm_start) == bool(cfg.MODEL.PRETRAIN_FILE):
            raise ValueError('Set exactly one of MODEL.WARM_START_FILE and MODEL.PRETRAIN_FILE')
        if warm_start:
            if not os.path.isfile(warm_start):
                raise FileNotFoundError('Warm-start checkpoint is missing: ' + warm_start)
            checkpoint = torch.load(warm_start, map_location='cpu', weights_only=False)
            old_state = checkpoint['net']
            current_state = model.state_dict()
            mismatched = [key for key, value in old_state.items()
                          if key in current_state and current_state[key].shape != value.shape]
            missing = set(current_state) - set(old_state)
            discarded = set(old_state) - set(current_state)
            if not mismatched and not missing and not discarded:
                model.load_state_dict(old_state, strict=True)
                print(f'Loaded exact architecture checkpoint at epoch '
                      f'{checkpoint.get("epoch")}: {warm_start}; fresh optimizer', flush=True)
            elif (cfg.MODEL.SEMANTIC.OFFLINE_FRAME_VISUAL and
                  cfg.MODEL.TEMPORAL.MODE == 'layerwise_spectral_query'):
                expected = {key for key in current_state if key.startswith((
                    'semantic_anchor.offline_visual.',
                    'semantic_anchor.offline_visual_role'))}
                if (checkpoint.get('epoch') != 30 or mismatched or discarded or
                        missing != expected or not expected):
                    raise ValueError(f'Offline Qwen warm start requires ordered v4 '
                                     f'epoch 30 plus scene adapter only: '
                                     f'shapes={mismatched[:5]}, '
                                     f'missing={sorted(missing - expected)[:5]}, '
                                     f'extra={sorted(discarded)[:5]}')
                model.load_state_dict(old_state, strict=False)
                print(f'Loaded ordered v4 epoch 30; initialized {len(expected)} '
                      'offline scene adapter tensors; fresh optimizer', flush=True)
            elif (cfg.MODEL.SEMANTIC.DYNAMIC_QWEN and
                  cfg.MODEL.TEMPORAL.MODE == 'layerwise_spectral_query'):
                expected = {key for key in current_state if key.startswith((
                    'semantic_anchor.dynamic_text.',
                    'semantic_anchor.dynamic_visual.',
                    'semantic_anchor.dynamic_text_role',
                    'semantic_anchor.dynamic_visual_role'))}
                if (checkpoint.get('epoch') != 30 or mismatched or discarded or
                        missing != expected or not expected):
                    raise ValueError(f'Per-frame Qwen warm start requires exact ordered v4 '
                                     f'epoch 30 plus only dynamic adapters: '
                                     f'shapes={mismatched[:5]}, '
                                     f'missing={sorted(missing - expected)[:5]}, '
                                     f'extra={sorted(discarded)[:5]}')
                model.load_state_dict(old_state, strict=False)
                print(f'Loaded ordered v4 epoch 30 from {warm_start}; '
                      f'initialized {len(expected)} per-frame Qwen tensors; fresh optimizer',
                      flush=True)
            elif (cfg.MODEL.SEMANTIC.SERIAL_FUSION and
                  cfg.MODEL.TEMPORAL.MODE == 'layerwise_spectral_query'):
                expected = {key for key in current_state
                            if key.startswith((
                                'semantic_anchor.serial_text.',
                                'semantic_anchor.serial_spectral.',
                                'semantic_anchor.serial_visual.',
                                'semantic_anchor.serial_text_search.',
                                'semantic_anchor.serial_visual_search.',
                                'semantic_anchor.serial_spectral_roles',
                                'semantic_anchor.serial_visual_roles'))}
                if (checkpoint.get('epoch') != 9 or mismatched or discarded or
                        missing != expected or not expected):
                    raise ValueError(f'Ordered Qwen fusion requires the exact v3 epoch 9 '
                                     f'plus adapter layers: shapes={mismatched[:5]}, '
                                     f'missing={sorted(missing - expected)[:5]}, '
                                     f'extra={sorted(discarded)[:5]}')
                model.load_state_dict(old_state, strict=False)
                print(f'Loaded structured v3 epoch 9 model from {warm_start}; '
                      f'initialized {len(expected)} ordered-interface tensors; fresh optimizer',
                      flush=True)
            elif (cfg.MODEL.SEMANTIC.TOKEN_PRIORS and
                  cfg.MODEL.TEMPORAL.MODE == 'layerwise_spectral_query'):
                expected = {key for key in current_state if key.startswith((
                    'semantic_anchor.text_token_projection.',
                    'semantic_anchor.visual_token_projection.',
                    'semantic_anchor.prototype_norm.',
                    'semantic_anchor.query_norm.',
                    'semantic_anchor.prior_attention.')) or
                    key == 'semantic_anchor.prior_scale' or
                    (cfg.MODEL.SEMANTIC.STRUCTURED_FUSION and key.startswith((
                        'semantic_anchor.structured_attention.',
                        'semantic_anchor.online_prototype_norm.',
                        'semantic_anchor.source_roles'))) or
                    (cfg.MODEL.SEMANTIC.STRUCTURED_FUSION and key in (
                        'semantic_anchor.structured_scale',
                        'semantic_anchor.target_match_scale',
                        'semantic_anchor.target_match_weight'))}
                if (checkpoint.get('epoch') != 8 or mismatched or discarded or
                        missing != expected or not expected):
                    raise ValueError(f'Qwen token warm start requires exact v1 epoch 8 '
                                     f'plus new prior layers only: shapes={mismatched[:5]}, '
                                     f'missing={sorted(missing - expected)[:5]}, '
                                     f'extra={sorted(discarded)[:5]}')
                model.load_state_dict(old_state, strict=False)
                print(f'Loaded Qwen fixed-anchor epoch 8 model from {warm_start}; '
                      f'initialized {len(expected)} token-prior tensors; fresh optimizer',
                      flush=True)
            elif not gmmt_enabled and cfg.MODEL.TEMPORAL.MODE == 'multi_template':
                if cfg.MODEL.TMOE.ALL_LAYERS:
                    expected_missing = {key for key in current_state
                                        if '.tmoe_' in key and key not in old_state}
                    expected_discarded = {key for key in old_state
                                          if key.endswith('.temporal_memory_scale') and
                                          key not in current_state}
                    if query_transfer == 'backbone_direct':
                        expected_discarded.update(
                            key for key in old_state
                            if key.startswith((
                                'temporal_context.update_projection.',
                                'temporal_context.recurrent.',
                                'temporal_context.state_query.',
                                'temporal_context.search_key.')) or
                            key == 'temporal_context.state_scale')
                    if image_template_mode == 'first_only':
                        expected_discarded.update(
                            key for key in old_state
                            if key == 'temporal_context.template_scale' or
                            key.startswith('temporal_context.template_attention.'))
                else:
                    expected_missing = {key for key in current_state
                                        if key.endswith('.temporal_memory_scale')}
                    expected_discarded = {key for key in old_state
                                          if key.startswith(('gmmt.', 'gmmt_head.'))}
                if mismatched or missing != expected_missing or discarded != expected_discarded:
                    raise ValueError(f'Direct-head warm start mismatch: shapes={mismatched[:8]}, '
                                     f'missing={sorted(missing - expected_missing)[:8]}, '
                                     f'extra={sorted(discarded - expected_discarded)[:8]}')
                model.load_state_dict({key: value for key, value in old_state.items()
                                       if key in current_state}, strict=False)
                print(f'Loaded shared HSI, TMoE, temporal and box-head tensors from '
                      f'{warm_start}; initialized {len(expected_missing)} new tensors and '
                      f'discarded {len(expected_discarded)} old tensors', flush=True)
            else:
                if checkpoint.get('epoch') != 20:
                    raise ValueError('The legacy BGR architecture transfer requires epoch 20')
                new_template = {key for key in current_state
                                if key == 'temporal_context.template_scale' or
                                key.startswith('temporal_context.template_attention.')}
                old_reliability = {key for key in old_state
                                   if key.startswith(('temporal_context.rgb_gate.',
                                                      'temporal_context.spectral_gate.',
                                                      'temporal_context.reliability.',
                                                      'temporal_context.score_logit.'))}
                if mismatched or missing != new_template or discarded != old_reliability:
                    raise ValueError(f'Warm-start model mismatch: shapes={mismatched[:8]}, '
                                     f'missing={sorted(missing - new_template)[:8]}, '
                                     f'extra={sorted(discarded - old_reliability)[:8]}')
                transferable = {key: value for key, value in old_state.items()
                                if key in current_state}
                model.load_state_dict(transferable, strict=False)
                print(f'Loaded {len(transferable)} tensors from BGR epoch 20: {warm_start}; '
                      f'initialized {len(new_template)} new template-attention tensors randomly')
        elif not resume_file:
            if not os.path.isfile(cfg.MODEL.PRETRAIN_FILE):
                raise FileNotFoundError('ViPT pretraining file is missing: ' + cfg.MODEL.PRETRAIN_FILE)
            pretrained_state = torch.load(cfg.MODEL.PRETRAIN_FILE, map_location='cpu',
                                          weights_only=False)['net']
            current_state = model.state_dict()
            incompatible = [key for key, value in pretrained_state.items()
                            if key in current_state and current_state[key].shape != value.shape]
            if incompatible:
                raise ValueError(f'ViPT pretrained shapes differ: {incompatible[:8]}')
            transferable = {key: value for key, value in pretrained_state.items()
                            if key in current_state and key.startswith(('backbone.', 'box_head.'))}
            required = ('backbone.patch_embed.proj.weight', 'backbone.blocks.0.attn.qkv.weight',
                        'box_head.conv1_ctr.0.weight')
            if not all(key in transferable for key in required):
                raise ValueError('ViPT checkpoint is missing shared RGB backbone or tracking-head weights')
            model.load_state_dict(transferable, strict=False)
            if trainable_transformer:
                copied = model.backbone.initialize_trainable_transformers_from_vipt()
                if copied != len(model.backbone.blocks):
                    raise ValueError('Every serial TMoE needs one initialized trainable ViT block')
                print(f'Initialized {copied} trainable DaSSP Transformer blocks from '
                      'their corresponding original ViPT blocks', flush=True)
            if model.gmmt_head is not None:
                model.gmmt_head.load_state_dict(model.box_head.state_dict())
            new_modules = ('HSI prompt, TMoE and target-query initializer'
                           if cfg.MODEL.TEMPORAL.MODE in ('first_template_query', 'learned_query_serial_tmoe',
                                                          'layerwise_spectral_query')
                           else 'new modules')
            message = (f'Loaded {len(transferable)} shared ViPT tensors from '
                       f'{cfg.MODEL.PRETRAIN_FILE}; {new_modules} start randomly')
            if trainable_transformer:
                message += '; additional Transformer blocks copied from loaded ViPT blocks'
            print(message)
        else:
            print(f'Building model for full training-state resume from {resume_file}', flush=True)
        model.requires_grad_(True)
        if model.semantic_anchor is not None:
            model.semantic_anchor.freeze_unused_serial_parameters()
        new_path_enabled = any((cfg.MODEL.MAMBA.ENABLE,
                                cfg.MODEL.DIFFUSION.ENABLE,
                                cfg.MODEL.HIVIT_PRIOR.ENABLE,
                                cfg.MODEL.PREV_SEARCH_MEM.ENABLE,
                                cfg.MODEL.HYBRID_ADAPTER.ENABLE,
                                cfg.MODEL.TEMPORAL_INTERACT.ENABLE))
        freeze_orig = bool(cfg.MODEL.BACKBONE_FREEZE.FREEZE_ORIG_ADAPTERS) and new_path_enabled
        unfreeze_last = int(cfg.MODEL.BACKBONE_FREEZE.UNFREEZE_LAST_N_BLOCKS)
        for name, parameter in model.backbone.named_parameters():
            prompt_trainable = (not freeze_orig and name.startswith(
                ('patch_embed_prompt_hsi.', 'prompt_hsi_blocks_new.', 'prompt_hsi_norms_new.')))
            block_trainable = False
            if unfreeze_last > 0 and name.startswith('blocks.'):
                try:
                    block_trainable = int(name.split('.')[1]) >= len(model.backbone.blocks) - unfreeze_last
                except (ValueError, IndexError):
                    block_trainable = False
            parameter.requires_grad_(prompt_trainable or block_trainable or
                name.startswith('cs_mamba.') or '.tmoe_' in name or
                name.endswith('.temporal_memory_scale') or '.serial_tmoe.' in name or
                '.trainable_transformer.' in name or '.layerwise_interaction.' in name)
        if freeze_orig:
            for name, parameter in model.backbone.named_parameters():
                if name.startswith(('patch_embed_prompt_hsi.', 'prompt_hsi_blocks_new.',
                                    'prompt_hsi_norms_new.')):
                    parameter.requires_grad_(False)
        # BandGroupedHiViTAdapter already applies the requested partial-freeze
        # policy at construction time.  Do not collapse it to ``fuse`` here:
        # Prompt/Adapter/Interaction are the intentionally trainable PEFT
        # layers, while group projectors and merge remain frozen according to
        # FREEZE_RATIO/UNFREEZE_LAST_N_LAYERS.
        if cfg.MODEL.HIVIT_PRIOR.FREEZE and model.dm_hot.hivit_prior is not None:
            # ``model.requires_grad_(True)`` above is convenient for loading
            # the base checkpoint but also resets child flags.  Reapply the
            # adapter's explicit partial-freeze policy after that call.
            model.dm_hot.hivit_prior._apply_freeze_policy(True)
            audit = model.dm_hot.hivit_prior.freeze_audit()
            print(f'HiViT freeze audit: trainable={audit["trainable"]:,}/'
                  f'{audit["total"]:,} ({100.0 * audit["ratio"]:.3f}%), '
                  f'trainable_first={audit["trainable_names"][:6]}', flush=True)
        trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_count = sum(p.numel() for p in model.parameters())
        print(f'v057 freeze audit: trainable={trainable_count:,}/{total_count:,} '
              f'({100.0 * trainable_count / max(total_count, 1):.3f}%), '
              f'freeze_orig_adapters={freeze_orig}, unfreeze_last={unfreeze_last}', flush=True)
        if not any(parameter.requires_grad for parameter in model.backbone.parameters()):
            raise ValueError('No HSI prompt or TMoE backbone parameters were selected')
        print('Only HSI prompt, TMoE and configured additional Transformer blocks '
              'train inside the ViPT backbone')
        return model

    if gmmt_enabled:
        if training:
            baseline_file = cfg.MODEL.GMMT.BASELINE_FILE
            if not baseline_file or not os.path.isfile(baseline_file):
                raise FileNotFoundError("GMMT training needs a trained DaSSP baseline checkpoint: " + baseline_file)
            checkpoint = torch.load(baseline_file, map_location="cpu", weights_only=False)
            state = checkpoint.get("net", checkpoint)
            baseline_state = {k: v for k, v in model.state_dict().items()
                              if not k.startswith(("gmmt.", "gmmt_head.", "temporal_context."))
                              and '.tmoe_' not in k}
            missing = set(baseline_state) - set(state)
            extra = set(state) - set(baseline_state)
            mismatch = [k for k in set(baseline_state) & set(state)
                        if baseline_state[k].shape != state[k].shape]
            if missing or extra or mismatch:
                raise ValueError(f"DaSSP baseline incompatible: {len(missing)} missing, "
                                 f"{len(extra)} extra, {len(mismatch)} shape mismatches; "
                                 f"missing examples={sorted(missing)[:8]}; extra examples={sorted(extra)[:8]}")
            model.load_state_dict(state, strict=False)
            if model.gmmt_head is not None:
                model.gmmt_head.load_state_dict(model.box_head.state_dict())
            if cfg.MODEL.GMMT.TRAINING_MODE == "target_residual":
                reference_file = cfg.MODEL.GMMT.REFERENCE_FILE
                if not reference_file or not os.path.isfile(reference_file):
                    raise FileNotFoundError("Residual GMMT needs a trained reference checkpoint: " + reference_file)
                reference_state = torch.load(reference_file, map_location="cpu", weights_only=False)["net"]
                missing_reference, unexpected_reference = model.load_state_dict(
                    reference_state, strict=cfg.MODEL.TEMPORAL.MODE == "none")
                if cfg.MODEL.TEMPORAL.MODE != 'none' and (
                        unexpected_reference or any(
                            not (key.startswith('temporal_context.') or '.tmoe_' in key)
                            for key in missing_reference)):
                    raise ValueError('Residual reference checkpoint is incompatible')
                residual_init = cfg.MODEL.GMMT.RESIDUAL_INIT_FILE
                if residual_init:
                    if cfg.MODEL.TEMPORAL.MODE != 'none' or cfg.MODEL.TMOE.ENABLED:
                        raise ValueError('Residual-only initialization requires no temporal or TMoE modules')
                    if not os.path.isfile(residual_init):
                        raise FileNotFoundError('Residual initialization checkpoint missing: ' + residual_init)
                    residual_state = torch.load(residual_init, map_location='cpu', weights_only=False)['net']
                    model.load_state_dict(residual_state, strict=True)
            if cfg.MODEL.TEMPORAL.MODE != "none":
                temporal_init = cfg.MODEL.TEMPORAL.INIT_FILE
                if not temporal_init or not os.path.isfile(temporal_init):
                    raise FileNotFoundError("Temporal training needs the trained dual-route checkpoint: " + temporal_init)
                temporal_state = torch.load(temporal_init, map_location="cpu", weights_only=False)["net"]
                if cfg.MODEL.TEMPORAL.MODE == 'multi_template':
                    current = model.state_dict()
                    temporal_state = {key: value for key, value in temporal_state.items()
                                      if key in current and current[key].shape == value.shape}
                missing, unexpected = model.load_state_dict(temporal_state, strict=False)
                if unexpected or any(not (key.startswith("temporal_context.") or
                                          (cfg.MODEL.TMOE.ENABLED and '.tmoe_' in key))
                                     for key in missing):
                    raise ValueError(f"Temporal init incompatible: missing={missing[:8]}, unexpected={unexpected[:8]}")
                model.gmmt.requires_grad_(False)
                if cfg.MODEL.GMMT.TRAIN_TEMPORAL_DENOISER:
                    if model.gmmt.mode != 'residual':
                        raise ValueError('Temporal denoiser training requires residual GMMT')
                    model.gmmt.denoiser.requires_grad_(True)
        for p in model.backbone.parameters():
            p.requires_grad_(False)
        if cfg.MODEL.TMOE.ENABLED:
            for name, param in model.backbone.named_parameters():
                if '.tmoe_' in name:
                    param.requires_grad_(True)
        for p in model.box_head.parameters():
            p.requires_grad_(False)
        if cfg.MODEL.GMMT.RGB_ONLY_CONDITION:
            model.gmmt.spectral_matcher.requires_grad_(False)
        return model

    if ('OSTrack' in cfg.MODEL.PRETRAIN_FILE or 'ViPT' in cfg.MODEL.PRETRAIN_FILE) and training:
        checkpoint = torch.load(cfg.MODEL.PRETRAIN_FILE, map_location="cpu", weights_only=False)
        missing_keys, unexpected_keys = model.load_state_dict(checkpoint["net"], strict=False)
        print('Load pretrained model from: ' + cfg.MODEL.PRETRAIN_FILE)
        _report_incompatible('Load pretrained model', missing_keys, unexpected_keys)

    # print ('---------pre-------------')
    # print ('model.backbone.norm = ', model.backbone.norm.state_dict())
    # print ('model.backbone.norm2 = ', model.backbone.norm2.state_dict())
    # print ('model.backbone.norm3 = ', model.backbone.norm3.state_dict())
    # for k,v in model.named_parameters():
        # print (k)
    # torch.save(model.backbone.norm.state_dict(), 'backbone_norm.pth')
    # raise Exception
    # model.backbone.norm2.load_state_dict(model.backbone.norm.state_dict())
    # model.backbone.norm3.load_state_dict(model.backbone.norm.state_dict())
    # print ('---------last-------------')
    # print ('model.backbone.norm = ', model.backbone.norm.state_dict())
    # print ('model.backbone.norm2 = ', model.backbone.norm2.state_dict())
    # print ('model.backbone.norm3 = ', model.backbone.norm3.state_dict())
    # raise Exception
    return model


if __name__ == '__main__':
    import importlib
    config_module = importlib.import_module("lib.config.%s.config" % 'vipt')
    cfg = config_module.cfg
    config_module.update_config_from_file('/home/lz/PycharmProjects/dev/ViPT/experiments/vipt/deep_all.yaml')
    net = build_viptrack(cfg, training=True)
    # for n, p in net.named_parameters():
    #     print(n)
        # if "prompt" in n and cfg.TRAIN.PROMPT.DATATYPE in n:
        #     # p.requires_grad = True
        #     print(n)
        # else:
        #     # p.requires_grad = False
        #     pass
