import math
from lib.models.vipt import build_viptrack
from lib.test.tracker.basetracker import BaseTracker
import torch
import torch.nn.functional as F
from lib.test.tracker.vis_utils import gen_visualization
from lib.test.utils.hann import hann2d
from lib.train.data.processing_utils import sample_target
# for debug
import cv2
import os
import vot
from lib.test.tracker.data_utils import PreprocessorHSI
from lib.utils.box_ops import clip_box
from lib.utils.ce_utils import generate_mask_cond
from lib.models.vipt.target_query import detached_backbone_query, crop_predicted_template
from lib.models.vipt.semantic_cache import load_text_vectors, load_token_priors, load_frame_visual


class ViPTTrack(BaseTracker):
    def __init__(self, params):
        super(ViPTTrack, self).__init__(params)
        network = build_viptrack(params.cfg, training=False)
        checkpoint = torch.load(self.params.checkpoint, map_location='cpu', weights_only=False)
        use_ema = bool(getattr(params.cfg.TEST, 'USE_EMA', False))
        state_key = 'ema_net' if use_ema and 'ema_net' in checkpoint else 'net'
        missing, unexpected = network.load_state_dict(
            checkpoint[state_key], strict=False)
        print(f'Inference checkpoint ({state_key}) strict=False audit: missing={len(missing)}, '
              f'unexpected={len(unexpected)}, missing_first={list(missing)[:6]}, '
              f'unexpected_first={list(unexpected)[:6]}', flush=True)
        # network.load_state_dict(torch.load(self.params.checkpoint, map_location='cpu'), strict=True) ## second stage
        self.cfg = params.cfg
        requested = getattr(params, 'temporal_ablation', 'configured')
        self.runtime_temporal_mode = self.cfg.MODEL.TEMPORAL.MODE if requested == 'configured' else requested
        if self.cfg.MODEL.TEMPORAL.MODE in ('first_template_query', 'learned_query_serial_tmoe',
                                           'layerwise_spectral_query') and \
                self.runtime_temporal_mode != self.cfg.MODEL.TEMPORAL.MODE:
            raise ValueError('A direct-query checkpoint requires its configured inference protocol')
        self.preserve_first_token = bool(
            self.runtime_temporal_mode in ('spatiotemporal', 'first_template_query') and
            getattr(self.cfg.MODEL.TEMPORAL, 'PRESERVE_FIRST_TOKEN', False))
        self.history_guard = bool(getattr(params, 'history_guard', False))
        if self.runtime_temporal_mode == 'layerwise_spectral_query' and self.history_guard:
            raise ValueError('Layerwise spectral query does not use a score-based history guard')
        image_template_mode = getattr(self.cfg.MODEL.TEMPORAL, 'IMAGE_TEMPLATE_MODE', 'sampled')
        requested_history = getattr(params, 'multi_template_history', 'configured')
        self.multi_template_history = (
            'first_only' if image_template_mode == 'first_only' else 'predicted'
        ) if requested_history == 'configured' else requested_history
        self.multi_template_query = getattr(params, 'multi_template_query', 'recurrent')
        self.record_frame_diagnostics = bool(getattr(params, 'record_frame_diagnostics', False))
        if self.multi_template_history not in ('predicted', 'first_only'):
            raise ValueError(f'Unknown multi-template history: {self.multi_template_history}')
        if image_template_mode == 'first_only' and self.multi_template_history != 'first_only':
            raise ValueError('Static-template training cannot evaluate with predicted image history')
        if self.runtime_temporal_mode in ('first_template_query', 'learned_query_serial_tmoe') and \
                self.multi_template_history != 'first_only':
            raise ValueError('Direct-query tracking never writes image-template history')
        if self.multi_template_query not in ('recurrent', 'reset'):
            raise ValueError(f'Unknown multi-template query: {self.multi_template_query}')
        if self.runtime_temporal_mode in ('first_template_query', 'learned_query_serial_tmoe') and \
                self.multi_template_query != 'recurrent':
            raise ValueError('Direct-query inference requires frame-to-frame query transfer')
        if (self.runtime_temporal_mode not in ('multi_template', 'first_template_query',
                                               'learned_query_serial_tmoe') and
                (self.multi_template_history != 'predicted' or self.multi_template_query != 'recurrent')):
            raise ValueError('Multi-template ablations require a multi-template checkpoint')
        if self.runtime_temporal_mode not in ('none', 'first_only', 'history',
                                              'history_state', 'spatiotemporal', 'first_template_query',
                                              'learned_query_serial_tmoe', 'layerwise_spectral_query'):
            raise ValueError(f"Unknown temporal ablation: {self.runtime_temporal_mode}")
        if (self.runtime_temporal_mode in ('history', 'history_state', 'spatiotemporal') and
                self.cfg.MODEL.TEMPORAL.MODE not in ('history', 'history_state', 'spatiotemporal')):
            raise ValueError("History ablation requires a checkpoint with a history adapter")
        if self.runtime_temporal_mode == 'history_state' and self.cfg.MODEL.TEMPORAL.MODE != 'history_state':
            raise ValueError("State ablation requires a checkpoint with a state adapter")
        self.network = network.cuda()
        self.network.eval()
        if (self.cfg.MODEL.SEMANTIC.DYNAMIC_QWEN and
                self.cfg.MODEL.SEMANTIC.OFFLINE_FRAME_VISUAL):
            raise ValueError('Online and offline Qwen frame priors are exclusive')
        self.qwen_runtime = None
        if self.cfg.MODEL.SEMANTIC.DYNAMIC_QWEN:
            from lib.models.vipt.dynamic_qwen import shared_causal_qwen_prior
            self.qwen_runtime = shared_causal_qwen_prior(self.cfg)
        self.preprocessor = PreprocessorHSI()
        self.state = None

        self.feat_sz = self.cfg.TEST.SEARCH_SIZE // self.cfg.MODEL.BACKBONE.STRIDE
        # motion constrain
        self.output_window = hann2d(torch.tensor([self.feat_sz, self.feat_sz]).long(), centered=True).cuda()

        # for debug
        if getattr(params, 'debug', None) is None:
            setattr(params, 'debug', 0)
        self.use_visdom = False #params.debug
        self.debug = params.debug
        self.frame_id = 0
        # for save boxes from all queries
        self.save_all_boxes = params.save_all_boxes
        self.box_clip_margin = getattr(params, 'box_clip_margin', 0)
        if self.box_clip_margin < 0:
            raise ValueError('box_clip_margin must be nonnegative')

    def initialize(self, image, info: dict):
        self.network.reset_temporal_state()
        # forward the template once
        z_patch_arr, resize_factor, z_amask_arr  = sample_target(image, info['init_bbox'], self.params.template_factor,
                                                    output_sz=self.params.template_size)
        self.z_patch_arr = z_patch_arr
        template = self.preprocessor.process(z_patch_arr)
        with torch.no_grad():
            self.z_tensor = template

        self.box_mask_z = None
        self.template_bbox = self.transform_bbox_to_crop(info['init_bbox'], resize_factor,
                                                         template.device).reshape(-1, 4)
        if self.cfg.MODEL.BACKBONE.CE_LOC:
            self.box_mask_z = generate_mask_cond(self.cfg, 1, template.device, self.template_bbox)

        # save states
        self.state = info['init_bbox']
        self._last_valid_crop_state = self.state.copy()
        self._active_crop_state = self.state.copy()
        self.frame_id = 0
        self.history_tensor = None
        self.history_bbox = None
        self.history_quality = None
        self.history_frame = None
        self.state_token = None
        self.state_tokens = None
        self.first_state_tokens = None
        self.layer_states = None
        self.layer_anchors = None
        self.fixed_prototype = None
        self.spectral_prototype = None
        self.dynamic_template = None
        self.semantic_text = None
        self.semantic_gate = None
        self.semantic_prior = None
        self.semantic_padding = None
        self.semantic_dynamic_prior = None
        self.semantic_dynamic_padding = None
        self.semantic_source = info.get('semantic_template_path')
        if self.runtime_temporal_mode == 'layerwise_spectral_query':
            with torch.no_grad():
                initial_template = self.z_tensor
                if self.network.semantic_anchor is not None:
                    source = info.get('semantic_template_path')
                    if not source:
                        raise ValueError('Semantic checkpoint requires the first-frame source path')
                    if self.cfg.MODEL.SEMANTIC.TOKEN_PRIORS:
                        embedding, text_tokens, text_mask, visual_tokens = load_token_priors(
                            self.cfg.MODEL.SEMANTIC.CACHE_ROOT, [source],
                            self.cfg.MODEL.SEMANTIC.TEXT_DIM, self.z_tensor.device)
                        self.semantic_prior, self.semantic_padding = (
                            self.network.semantic_anchor.project_prior(
                                text_tokens, text_mask, visual_tokens))
                    else:
                        embedding = load_text_vectors(
                            self.cfg.MODEL.SEMANTIC.CACHE_ROOT, [source],
                            self.cfg.MODEL.SEMANTIC.TEXT_DIM, self.z_tensor.device)
                    self.semantic_text, self.semantic_gate = self.network.semantic_anchor.prepare(
                        self.z_tensor, self.template_bbox, embedding)
                    initial_template = self.network.semantic_anchor.apply_bands(
                        self.z_tensor, self.semantic_gate)
                rgb, hsi = self.network.backbone.first_template_modal_features(initial_template)
                self.layer_anchors, self.fixed_prototype = self.network.target_query.initialize(
                    rgb, hsi, self.template_bbox)
                if self.network.semantic_anchor is not None:
                    self.layer_anchors = self.network.semantic_anchor.condition_queries(
                        self.layer_anchors, self.semantic_text)
                self.layer_anchors = self.layer_anchors.detach()
                self.fixed_prototype = self.fixed_prototype.detach()
                self.layer_states = self.layer_anchors.clone()
                self.spectral_prototype = self.fixed_prototype.clone()
        if self.runtime_temporal_mode == 'learned_query_serial_tmoe':
            with torch.no_grad():
                self.state_tokens = self.network.target_query.initial_query(1).detach()
        elif self.preserve_first_token:
            with torch.no_grad():
                first_rgb, first_spectral = self.network.backbone.first_template_modal_features(
                    self.z_tensor)
                initializer = (self.network.target_query if self.runtime_temporal_mode == 'first_template_query'
                               else self.network.temporal_context)
                self.first_state_tokens = initializer.initial_tokens(
                    first_rgb, first_spectral, self.template_bbox).detach()
        self.history_updates = 0
        self.history_guard_rejections = 0
        if self.save_all_boxes:
            '''save all predicted boxes'''
            all_boxes_save = info['init_bbox'] * self.cfg.MODEL.NUM_OBJECT_QUERIES
            return {"all_boxes": all_boxes_save}

    def track(self, image, info: dict = None, train_data_type="",
              return_head_diagnostics=False, head_policy="generated",
              sample_ensemble=1):
        if head_policy not in ("generated", "original", "score_gate"):
            raise ValueError(f"Unknown tracking head policy: {head_policy}")
        if head_policy != "generated" and self.network.gmmt is None:
            raise ValueError("Alternative head policies require a GMMT model")
        H, W, _ = image.shape
        self.frame_id += 1
        previous_state = self.state.copy()
        # A zero-width or zero-height reported box cannot define a search crop.
        # Keep the reported box unchanged and use the last valid crop only for sampling.
        self._active_crop_state = (self.state.copy() if self.state[2] > 0 and self.state[3] > 0
                                   else self._last_valid_crop_state.copy())
        x_patch_arr, resize_factor, x_amask_arr = sample_target(image, self._active_crop_state, self.params.search_factor,
                                                                output_sz=self.params.search_size) 
        search = self.preprocessor.process(x_patch_arr)

        if self.runtime_temporal_mode == 'learned_query_serial_tmoe':
            state_tokens = self.state_tokens
        elif self.runtime_temporal_mode == 'first_template_query':
            state_tokens = (self.state_tokens if self.state_tokens is not None
                            else self.first_state_tokens)
        elif self.runtime_temporal_mode == 'spatiotemporal' and self.preserve_first_token:
            state_tokens = self.network.temporal_context.conditioning_tokens(
                self.first_state_tokens, self.state_tokens)
        else:
            state_tokens = self.state_tokens if self.runtime_temporal_mode == 'spatiotemporal' else None

        with torch.no_grad():
            x_tensor = search
            # merge the template and the search
            # run the transformer
            out_dict = self.network.forward(
                template=self.z_tensor, search=x_tensor, ce_template_mask=self.box_mask_z,
                train_data_type=train_data_type, template_bbox=self.template_bbox,
                sample_ensemble=sample_ensemble,
                history_template=(self.history_tensor if self.runtime_temporal_mode in
                                  ('history', 'history_state', 'spatiotemporal') else None),
                history_bbox=self.history_bbox,
                history_quality=self.history_quality,
                state_token=(self.state_token if self.runtime_temporal_mode == 'history_state' else None),
                state_tokens=state_tokens,
                first_tokens=(self.first_state_tokens if self.runtime_temporal_mode == 'first_template_query' else None),
                layer_states=self.layer_states,
                layer_anchors=self.layer_anchors,
                fixed_prototype=self.fixed_prototype,
                spectral_prototype=self.spectral_prototype,
                dynamic_template=self.dynamic_template,
                semantic_text=self.semantic_text,
                semantic_gate=self.semantic_gate,
                semantic_prior=self.semantic_prior,
                semantic_padding=self.semantic_padding,
                semantic_dynamic_prior=self.semantic_dynamic_prior,
                semantic_dynamic_padding=self.semantic_dynamic_padding,
                return_generated_feature=(self.runtime_temporal_mode in
                                          ('history_state', 'spatiotemporal') or
                                          (self.runtime_temporal_mode == 'first_template_query' and
                                           getattr(self.cfg.MODEL.TEMPORAL, 'QUERY_TRANSFER',
                                                   'predicted_update') != 'backbone_direct')),
                history_guard=self.history_guard and self.runtime_temporal_mode != 'multi_template')

        # add hann windows
        pred_score_map = out_dict['score_map']
        response = self.output_window * pred_score_map
        head = self.network.gmmt_head if self.network.gmmt is not None else self.network.box_head
        pred_boxes, best_score = head.cal_bbox(response, out_dict['size_map'], out_dict['offset_map'], return_score=True)
        max_score = best_score[0][0].item()
        pred_boxes = pred_boxes.view(-1, 4)
        # Baseline: Take the mean of all pred boxes as the final result
        pred_box = (pred_boxes.mean(
            dim=0) * self.params.search_size / resize_factor).tolist() 
        head_diagnostics = {}
        if (return_head_diagnostics or head_policy != "generated") and self.network.gmmt is not None:
            with torch.no_grad():
                fused = self.network.search_feature_map(out_dict['backbone_feat'])
                base_score, _, base_size, base_offset = self.network.box_head(fused)
                base_response = self.output_window * base_score
                base_boxes, base_best = self.network.box_head.cal_bbox(
                    base_response, base_size, base_offset, return_score=True)
                base_box = (base_boxes.view(-1, 4).mean(dim=0) *
                            self.params.search_size / resize_factor).tolist()
                head_diagnostics = {
                    "original_head_same_crop_bbox": clip_box(
                        self.map_box_back(base_box, resize_factor), H, W, margin=self.box_clip_margin),
                    "original_head_same_crop_score": base_best[0][0].item(),
                    "generated_head_score": max_score,
                }
        head_choice = "direct" if self.network.gmmt is None else "generated"
        if head_policy == "original" or (head_policy == "score_gate" and
                head_diagnostics["original_head_same_crop_score"] >= max_score + 0.02):
            pred_box = head_diagnostics["original_head_same_crop_bbox"]
            max_score = head_diagnostics["original_head_same_crop_score"]
            head_choice = "original"
        if (head_choice == "generated" and self.history_guard and
                'first_only_score_map' in out_dict):
            first_response = self.output_window * out_dict['first_only_score_map']
            first_boxes, first_score = self.network.gmmt_head.cal_bbox(
                first_response, out_dict['first_only_size_map'],
                out_dict['first_only_offset_map'], return_score=True)
            first_box = first_boxes.view(-1, 4).mean(dim=0)
            generated_box = pred_boxes.mean(dim=0)
            distance = torch.linalg.vector_norm(first_box[:2] - generated_box[:2])
            target_size = torch.sqrt((first_box[2] * first_box[3]).clamp_min(1e-6))
            scale = torch.sqrt((generated_box[2] * generated_box[3]).clamp_min(1e-6) /
                               (first_box[2] * first_box[3]).clamp_min(1e-6))
            first_best = first_score[0][0].item()
            if (distance.item() > 0.5 * target_size.item() or
                    not 1 / 1.6 <= scale.item() <= 1.6 or
                    max_score < first_best - 0.05):
                pred_box = (first_box * self.params.search_size / resize_factor).tolist()
                pred_boxes = first_boxes
                max_score = first_best
                head_choice = "first_only_guard"
                self.history_guard_rejections += 1
                self.history_tensor = None
                self.history_bbox = None
                self.history_quality = None
                self.history_frame = None
                self.state_token = None
                self.state_tokens = None
        # get the final box result
        self.state = (pred_box if head_choice == "original" else
                      clip_box(self.map_box_back(pred_box, resize_factor), H, W,
                               margin=self.box_clip_margin))
        if self.state[2] > 0 and self.state[3] > 0:
            self._last_valid_crop_state = self.state.copy()
        history_accepted = False
        if self.runtime_temporal_mode == 'layerwise_spectral_query':
            with torch.no_grad():
                self.layer_states, self.spectral_prototype = self.network.target_query.advance(
                    out_dict, self.fixed_prototype, self.spectral_prototype)
                self.dynamic_template = crop_predicted_template(
                    x_tensor, pred_boxes.reshape(-1, 4),
                    output_size=self.cfg.TEST.TEMPLATE_SIZE,
                    factor=self.cfg.TEST.TEMPLATE_FACTOR)
                if self.qwen_runtime is not None:
                    if not self.semantic_source:
                        raise ValueError('Per-frame Qwen needs the first-frame source path')
                    text_tokens, text_mask, visual_tokens = self.qwen_runtime.observe(
                        self.z_tensor, self.template_bbox, x_tensor,
                        pred_boxes.reshape(-1, 4), [self.semantic_source])
                    self.semantic_dynamic_prior, self.semantic_dynamic_padding = (
                        self.network.semantic_anchor.project_prior(
                            text_tokens, text_mask, visual_tokens))
                elif self.cfg.MODEL.SEMANTIC.OFFLINE_FRAME_VISUAL:
                    frame_path = (info or {}).get('frame_path')
                    if not frame_path:
                        raise ValueError('Offline Qwen tracking requires the current frame path')
                    scene_tokens = load_frame_visual(
                        self.cfg.MODEL.SEMANTIC.FRAME_CACHE_ROOT, [frame_path],
                        self.cfg.MODEL.SEMANTIC.TEXT_DIM, x_tensor.device)
                    self.semantic_dynamic_prior = (
                        self.network.semantic_anchor.project_frame_visual(scene_tokens))
                    self.semantic_dynamic_padding = None
            history_accepted = True  # unconditional next-frame template write
            self.history_updates += 1
            self.history_frame = self.frame_id
        elif self.runtime_temporal_mode == 'learned_query_serial_tmoe':
            with torch.no_grad():
                self.state_tokens = self.network.target_query.next_query(
                    out_dict, state_tokens).detach()
        elif self.runtime_temporal_mode == 'first_template_query':
            with torch.no_grad():
                self.state_tokens = detached_backbone_query(out_dict, state_tokens)
        elif self.runtime_temporal_mode in ('history', 'history_state', 'spatiotemporal'):
            temporal = self.cfg.MODEL.TEMPORAL
            old_cx = previous_state[0] + 0.5 * previous_state[2]
            old_cy = previous_state[1] + 0.5 * previous_state[3]
            new_cx = self.state[0] + 0.5 * self.state[2]
            new_cy = self.state[1] + 0.5 * self.state[3]
            center_shift = math.hypot(new_cx - old_cx, new_cy - old_cy) / max(
                math.sqrt(previous_state[2] * previous_state[3]), 1.0)
            scale_ratio = math.sqrt(max(self.state[2] * self.state[3], 1.0) /
                                    max(previous_state[2] * previous_state[3], 1.0))
            acceptable = (max_score >= temporal.MIN_SCORE and
                          center_shift <= temporal.MAX_CENTER_SHIFT and
                          1 / temporal.MAX_SCALE_RATIO <= scale_ratio <= temporal.MAX_SCALE_RATIO and
                          head_choice != 'first_only_guard')
            if self.runtime_temporal_mode == 'spatiotemporal':
                reliability = out_dict.get('temporal_reliability')
                if reliability is not None:
                    acceptable = acceptable and reliability.item() >= temporal.MIN_RELIABILITY
            if self.runtime_temporal_mode == 'spatiotemporal' and acceptable:
                context = self.network.temporal_context
                with torch.no_grad():
                    if self.preserve_first_token:
                        previous_tokens = (self.state_tokens if self.state_tokens is not None
                                           else self.first_state_tokens)
                    else:
                        if self.state_tokens is None:
                            self.state_tokens = context.initial_tokens(
                                out_dict['state_template_rgb'], out_dict['state_template_spectral'],
                                self.template_bbox)
                        previous_tokens = self.state_tokens
                    self.state_tokens = context.update_tokens(
                        previous_tokens, out_dict['generated_feature'],
                        out_dict['state_search_rgb'], out_dict['state_search_spectral'],
                        pred_boxes.view(-1, 4),
                        quality=pred_boxes.new_full((1,), max_score)).detach()
            if acceptable and self.runtime_temporal_mode == 'history_state':
                self.state_token = self.network.temporal_context.state_from_feature(
                    out_dict['generated_feature'], pred_boxes.view(-1, 4)).detach()
            if acceptable and self.frame_id % temporal.UPDATE_INTERVAL == 0:
                patch, factor, _ = sample_target(
                    image, self.state, self.params.template_factor,
                    output_sz=self.params.template_size)
                self.history_tensor = self.preprocessor.process(patch)
                self.history_bbox = self.transform_bbox_to_crop(
                    self.state, factor, self.history_tensor.device).reshape(-1, 4)
                self.history_quality = self.history_tensor.new_full((1,), min(max_score, 1.0))
                self.history_frame = self.frame_id
                history_accepted = True
                self.history_updates += 1

        memory_diagnostics = {}
        if self.record_frame_diagnostics and self.runtime_temporal_mode == 'first_template_query':
            with torch.no_grad():
                memory_diagnostics['selected_template_frames'] = []
                memory_diagnostics['auxiliary_anchor_cosine'] = []
                memory_diagnostics['query_anchor_cosine'] = (
                    None if self.state_tokens is None else
                    F.cosine_similarity(self.state_tokens, self.first_state_tokens,
                                        dim=-1).mean().item())

        # for debug
        if self.debug == 1:
            x1, y1, w, h = self.state
            image_BGR = cv2.cvtColor(image[:,:,:3], cv2.COLOR_RGB2BGR)
            cv2.rectangle(image_BGR, (int(x1), int(y1)), (int(x1 + w), int(y1 + h)), color=(0, 0, 255), thickness=2)
            cv2.putText(image_BGR, 'max_score:' + str(round(max_score, 3)), (40, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1,
                            (0, 255, 255), 2)
            cv2.imshow('debug_vis', image_BGR)
            cv2.waitKey(1)

        if self.save_all_boxes:
            '''save all predictions'''
            all_boxes = self.map_box_back_batch(pred_boxes * self.params.search_size / resize_factor, resize_factor)
            all_boxes_save = all_boxes.view(-1).tolist()  # (4N, )
            return {"target_bbox": self.state, "head_choice": head_choice,
                    "all_boxes": all_boxes_save,
                    "best_score": max_score, "history_accepted": history_accepted,
                    "history_age": (None if self.history_frame is None else self.frame_id - self.history_frame),
                    **head_diagnostics, **memory_diagnostics}
        else:
            return {"target_bbox": self.state, "head_choice": head_choice,
                    "best_score": max_score, "history_accepted": history_accepted,
                    "history_age": (None if self.history_frame is None else self.frame_id - self.history_frame),
                    **head_diagnostics, **memory_diagnostics}

    def map_box_back(self, pred_box: list, resize_factor: float):
        cx_prev, cy_prev = (self._active_crop_state[0] + 0.5 * self._active_crop_state[2],
                            self._active_crop_state[1] + 0.5 * self._active_crop_state[3])
        cx, cy, w, h = pred_box
        half_side = 0.5 * self.params.search_size / resize_factor
        cx_real = cx + (cx_prev - half_side)
        cy_real = cy + (cy_prev - half_side)
        return [cx_real - 0.5 * w, cy_real - 0.5 * h, w, h]

    def map_box_back_batch(self, pred_box: torch.Tensor, resize_factor: float):
        cx_prev, cy_prev = (self._active_crop_state[0] + 0.5 * self._active_crop_state[2],
                            self._active_crop_state[1] + 0.5 * self._active_crop_state[3])
        cx, cy, w, h = pred_box.unbind(-1) # (N,4) --> (N,)
        half_side = 0.5 * self.params.search_size / resize_factor
        cx_real = cx + (cx_prev - half_side)
        cy_real = cy + (cy_prev - half_side)
        return torch.stack([cx_real - 0.5 * w, cy_real - 0.5 * h, w, h], dim=-1)


def get_tracker_class():
    return ViPTTrack
