import pdb
import math

from . import BaseActor
from lib.utils.box_ops import box_cxcywh_to_xyxy, box_xywh_to_xyxy, box_iou
import torch
from torch.nn import functional as F
from ...utils.heapmap_utils import generate_heatmap
from ...utils.ce_utils import generate_mask_cond, adjust_keep_rate
from lib.train.admin import multigpu
from lib.models.vipt.legacy_temporal_context import crop_predicted_history
from lib.models.vipt.target_query import detached_backbone_query, crop_predicted_template
from lib.models.vipt.semantic_cache import load_text_vectors, load_token_priors, load_frame_visual
from lib.test.utils.hann import hann2d
from lib.train.data import processing_utils as prutils
from lib.train.dataset.hsi3d import HSI3D


class ViPTActor(BaseActor):
    """ Actor for training ViPT models """

    def __init__(self, net, objective, loss_weight, settings, cfg=None):
        super().__init__(net, objective)
        self.loss_weight = loss_weight
        self.settings = settings
        self.bs = self.settings.batchsize 
        self.cfg = cfg
        if cfg.MODEL.SEMANTIC.DYNAMIC_QWEN and cfg.MODEL.SEMANTIC.OFFLINE_FRAME_VISUAL:
            raise ValueError('Online and offline Qwen frame priors are exclusive')
        self.qwen_runtime = None
        if cfg.MODEL.SEMANTIC.DYNAMIC_QWEN:
            from lib.models.vipt.dynamic_qwen import CausalQwenPrior
            self.qwen_runtime = CausalQwenPrior(cfg)

    def fix_bns(self):
        net = self.net.module if multigpu.is_multi_gpu(self.net) else self.net
        (net.gmmt_head if net.gmmt is not None else net.box_head).apply(self.fix_bn)

    def fix_bn(self, m):
        classname = m.__class__.__name__
        if classname.find('BatchNorm') != -1:
            m.eval()

    def __call__(self, data):
        """
        args:
            data - The input data, should contain the fields 'template', 'search', 'gt_bbox'.
            template_images: (N_t, batch, 3, H, W)
            search_images: (N_s, batch, 3, H, W)
        returns:
            loss    - the training loss
            status  -  dict containing detailed losses
        """
        supervision = getattr(self.cfg.TRAIN, 'CLIP_SUPERVISION', 'last')
        if supervision == 't3_temporal':
            return self.train_t3_temporal(data)
        if supervision == 'flat_multiframe':
            return self.train_flat_multiframe(data)
        if supervision == 'unordered_state_all':
            return self.train_unordered_state_all(data)
        if supervision == 'ordered_multi_template_all':
            return self.train_ordered_multi_template_all(data)
        if supervision in ('first_template_query_all', 'learned_query_serial_tmoe_all'):
            return self.train_direct_query_all(data)
        if supervision == 'layerwise_spectral_query_all':
            return self.train_layerwise_spectral_query(data)
        if supervision != 'last':
            if self.cfg.MODEL.TEMPORAL.MODE != 'spatiotemporal' or 'search_rgb_paths' not in data:
                raise ValueError('All-frame supervision requires spatiotemporal predicted-frame sampling')
            return self.train_predicted_clip_all_frames(data, supervision)
        # forward pass
        out_dict = self.forward_pass(data)

        # compute losses
        loss, status = self.compute_losses(out_dict, data)

        return loss, status

    def train_t3_temporal(self, data):
        """Run the configured ordered T=3 clip through one recurrent state slot.

        Processing with ``mode='sequence'`` returns ``search_images`` and
        ``search_anno`` as ``(T, B, ...)`` tensors.  Each frame is forwarded
        separately so the backbone, SST-Mamba and score refiner can write a
        detached state for the next frame.  The template and OPE interfaces
        remain unchanged.
        """
        searches = data['search_images']
        if not isinstance(searches, (list, tuple)):
            if searches.ndim < 5:
                raise ValueError(f'T=3 expects search_images (T,B,C,H,W), got {tuple(searches.shape)}')
            searches = [searches[index] for index in range(searches.shape[0])]
        num_frames = len(searches)
        if num_frames != 3:
            raise ValueError(f't3_temporal requires exactly 3 search frames, got {num_frames}')
        template = data['template_images'][0].reshape(-1, *data['template_images'].shape[-3:])
        template_box = data['template_anno'][0].reshape(-1, 4)
        search_annos = data['search_anno']
        if not isinstance(search_annos, (list, tuple)):
            if search_annos.ndim == 2:
                search_annos = [search_annos[index] for index in range(search_annos.shape[0])]
            else:
                search_annos = [search_annos[index] for index in range(search_annos.shape[0])]
        present_all = data.get('search_target_present')
        network = self.net.module if multigpu.is_multi_gpu(self.net) else self.net
        if hasattr(network, 'reset_temporal_state'):
            network.reset_temporal_state()
        mask = (generate_mask_cond(self.cfg, template.shape[0], template.device, template_box)
                if self.cfg.MODEL.BACKBONE.CE_LOC else None)
        keep_rate = (adjust_keep_rate(
            data['epoch'], warmup_epochs=self.cfg.TRAIN.CE_START_EPOCH,
            total_epochs=self.cfg.TRAIN.CE_START_EPOCH + self.cfg.TRAIN.CE_WARM_EPOCH,
            ITERS_PER_EPOCH=1, base_keep_rate=self.cfg.MODEL.BACKBONE.CE_KEEP_RATIO[0])
            if self.cfg.MODEL.BACKBONE.CE_LOC else None)
        losses, statuses = [], []
        previous_tokens = None
        previous_score = None
        for index in range(num_frames):
            frame = searches[index].reshape(-1, *searches[index].shape[-3:])
            frame_box = search_annos[index].reshape(-1, 4)
            present = (present_all[index] if present_all is not None else None)
            output = self.net(
                template=template, search=frame, ce_template_mask=mask,
                ce_keep_rate=keep_rate, train_data_type=self.settings.train_data_type,
                template_bbox=template_box, search_bbox=frame_box,
                search_target_present=present, prev_search_tokens=previous_tokens,
                prev_score_map=previous_score)
            gt = {'search_anno': frame_box.unsqueeze(0)}
            if present is not None:
                gt['search_target_present'] = present.unsqueeze(0) if present.ndim == 1 else present
            frame_loss, frame_status = self.compute_losses(output, gt)
            losses.append(frame_loss)
            statuses.append(frame_status)
            previous_tokens = output.get('next_search_tokens', output.get('temporal_tokens'))
            previous_score = output.get('score_map')
            if previous_tokens is not None:
                previous_tokens = previous_tokens.detach()
            if previous_score is not None:
                previous_score = previous_score.detach()
        loss = torch.stack(losses).mean()
        keys = sorted({key for status in statuses for key in status})
        status = {}
        for key in keys:
            values = [item[key] for item in statuses if key in item]
            if values and all(isinstance(value, (int, float)) for value in values):
                status[key] = sum(values) / len(values)
        status['Loss/total'] = loss.detach().item()
        status['Temporal/t3_frames'] = float(num_frames)
        status['Temporal/t3_state_reset'] = 1.0
        return loss, status

    def train_flat_multiframe(self, data):
        """Public causal protocol: independent GT-jittered pairs, one flattened loss.

        Random causal search IDs need not be ordered or unique, so no search
        frame may update another frame's crop, history, or target tokens here.
        """
        if self.cfg.DATA.SAMPLER_MODE != 'causal' or self.cfg.MODEL.TEMPORAL.MODE != 'none':
            raise ValueError('Flat multiframe training needs causal sampling and no recurrent temporal mode')
        if 'search_rgb_paths' in data or len(data['template_images']) != 1:
            raise ValueError('Flat multiframe training needs one processed template and processed searches')
        num_search = len(data['search_images'])
        if num_search < 2:
            raise ValueError('Flat multiframe training needs at least two search frames')
        template = data['template_images'][0].reshape(
            -1, *data['template_images'].shape[-3:])
        batch = template.shape[0]
        search = data['search_images'].reshape(
            -1, *data['search_images'].shape[-3:])
        template_bbox = data['template_anno'][0].reshape(batch, 4)
        search_bbox = data['search_anno'].reshape(-1, 4)
        if search.shape[0] != num_search * batch or search_bbox.shape[0] != search.shape[0]:
            raise ValueError('Flattened search images, boxes, and template batch do not align')
        template = template.unsqueeze(0).expand(num_search, *template.shape).reshape(
            -1, *template.shape[1:])
        template_bbox = template_bbox.unsqueeze(0).expand(num_search, batch, 4).reshape(-1, 4)
        mask = (generate_mask_cond(self.cfg, template.shape[0], template.device, template_bbox)
                if self.cfg.MODEL.BACKBONE.CE_LOC else None)
        keep_rate = (adjust_keep_rate(
            data['epoch'], warmup_epochs=self.cfg.TRAIN.CE_START_EPOCH,
            total_epochs=self.cfg.TRAIN.CE_START_EPOCH + self.cfg.TRAIN.CE_WARM_EPOCH,
            ITERS_PER_EPOCH=1, base_keep_rate=self.cfg.MODEL.BACKBONE.CE_KEEP_RATIO[0])
            if self.cfg.MODEL.BACKBONE.CE_LOC else None)
        output = self.net(
            template=template, search=search, ce_template_mask=mask,
            ce_keep_rate=keep_rate, train_data_type=self.settings.train_data_type,
            template_bbox=template_bbox, search_bbox=search_bbox)
        loss, status = self.compute_losses(output, {'search_anno': search_bbox.unsqueeze(0)})
        status['Clip/supervised_frames'] = float(num_search)
        status['Clip/flat_pairs'] = float(search.shape[0])
        return loss, status

    def train_unordered_state_all(self, data):
        """Supervise all GT-jittered searches while propagating predicted state.

        Search crops are independent of other search frames. Sample order is
        used only for appearance memory; no search ground truth enters memory.
        """
        if self.cfg.DATA.SAMPLER_MODE != 'causal' or self.cfg.MODEL.TEMPORAL.MODE != 'spatiotemporal':
            raise ValueError('Unordered state training needs causal sampling and spatiotemporal mode')
        if not self.cfg.MODEL.TMOE.ENABLED or not self.cfg.MODEL.TEMPORAL.PRESERVE_FIRST_TOKEN:
            raise ValueError('Unordered state training needs TMoE and preserved first-frame tokens')
        if 'search_rgb_paths' in data or len(data['template_images']) != 1:
            raise ValueError('Unordered state training needs processed searches and one template')
        num_search = len(data['search_images'])
        if num_search < 2:
            raise ValueError('Unordered state training needs at least two searches')
        template = data['template_images'][0].reshape(-1, *data['template_images'].shape[-3:])
        batch = template.shape[0]
        searches = data['search_images'].reshape(num_search, batch, *data['search_images'].shape[-3:])
        search_boxes = data['search_anno'].reshape(num_search, batch, 4)
        template_box = data['template_anno'][0].reshape(batch, 4)
        mask = (generate_mask_cond(self.cfg, batch, template.device, template_box)
                if self.cfg.MODEL.BACKBONE.CE_LOC else None)
        keep_rate = (adjust_keep_rate(
            data['epoch'], warmup_epochs=self.cfg.TRAIN.CE_START_EPOCH,
            total_epochs=self.cfg.TRAIN.CE_START_EPOCH + self.cfg.TRAIN.CE_WARM_EPOCH,
            ITERS_PER_EPOCH=1, base_keep_rate=self.cfg.MODEL.BACKBONE.CE_KEEP_RATIO[0])
            if self.cfg.MODEL.BACKBONE.CE_LOC else None)
        network = self.net.module if multigpu.is_multi_gpu(self.net) else self.net
        context = network.temporal_context
        with torch.no_grad():
            first_rgb, first_spectral = network.backbone.first_template_modal_features(template)
        first_tokens = context.initial_tokens(first_rgb, first_spectral, template_box)
        updated_tokens = previous = None
        predictions, score_maps, generation_losses, quality_losses = [], [], [], []
        quality_targets = []

        for index in range(num_search):
            history = history_box = history_score = None
            state_tokens = context.conditioning_tokens(first_tokens, updated_tokens)
            if previous is not None:
                with torch.no_grad():
                    size = previous['score_map'].shape[-1]
                    window = hann2d(torch.tensor([size, size])).to(previous['score_map'])
                    predicted, best_score = network.gmmt_head.cal_bbox(
                        window * previous['score_map'], previous['size_map'],
                        previous['offset_map'], return_score=True)
                    predicted = predicted.detach().reshape(batch, 4)
                    history_score = best_score.detach().reshape(batch)
                    history, history_box = crop_predicted_history(
                        searches[index - 1], predicted,
                        output_size=self.cfg.DATA.TEMPLATE.SIZE,
                        factor=self.cfg.DATA.TEMPLATE.FACTOR)
                    # The preceding frame's annotation labels reliability only.
                    quality_target = box_iou(
                        box_cxcywh_to_xyxy(predicted.float()).clamp(0, 1),
                        box_xywh_to_xyxy(search_boxes[index - 1].float()).clamp(0, 1)
                    )[0].clamp(0, 1)
                updated_tokens = context.update_tokens(
                    first_tokens if updated_tokens is None else updated_tokens,
                    previous['generated_feature'].detach(),
                    previous['state_search_rgb'].detach(),
                    previous['state_search_spectral'].detach(),
                    predicted, quality=history_score)
                state_tokens = context.conditioning_tokens(first_tokens, updated_tokens)

            # search_bbox is read only by the GMMT reconstruction loss. Neither
            # backbone conditioning nor the next state update consumes it.
            output = self.net(
                template=template, search=searches[index],
                ce_template_mask=mask, ce_keep_rate=keep_rate,
                train_data_type=self.settings.train_data_type,
                template_bbox=template_box, search_bbox=search_boxes[index],
                history_template=history, history_bbox=history_box,
                history_quality=history_score, state_tokens=state_tokens,
                return_generated_feature=True)
            if 'gmmt_loss' not in output:
                raise RuntimeError(f'Missing GMMT supervision on search {index + 1}')
            if previous is not None:
                if 'temporal_reliability' not in output:
                    raise RuntimeError(f'Missing history reliability on search {index + 1}')
                with torch.autocast(device_type=output['temporal_reliability'].device.type,
                                    enabled=False):
                    quality_losses.append(F.binary_cross_entropy(
                        output['temporal_reliability'].float(), quality_target.float()))
                quality_targets.append(quality_target.mean().detach())
            predictions.append(output['pred_boxes'])
            score_maps.append(output['score_map'])
            generation_losses.append(output['gmmt_loss'])
            previous = output

        mean_generation = torch.stack(generation_losses).mean()
        flat_output = {'pred_boxes': torch.cat(predictions, dim=0),
                       'score_map': torch.cat(score_maps, dim=0),
                       'gmmt_loss': mean_generation}
        flat_boxes = search_boxes.reshape(-1, 4)
        loss, status = self.compute_losses(flat_output, {'search_anno': flat_boxes.unsqueeze(0)})
        track_loss = loss - self.cfg.TRAIN.GMMT_LOSS_WEIGHT * mean_generation
        quality_loss = torch.stack(quality_losses).mean()
        loss = loss + self.cfg.TRAIN.TEMPORAL_QUALITY_WEIGHT * quality_loss
        status['Loss/total'] = loss.detach().item()
        status['Loss/track'] = track_loss.detach().item()
        status['Loss/temporal_quality'] = quality_loss.detach().item()
        status['Temporal/quality_target_iou'] = torch.stack(quality_targets).mean().item()
        status['Temporal/supervised_frames'] = float(num_search)
        status['Temporal/gmmt_supervised_frames'] = float(num_search)
        status['Temporal/unroll_steps'] = float(num_search - 1)
        status['Temporal/first_tokens'] = float(first_tokens.shape[1])
        status['Temporal/condition_tokens'] = float(state_tokens.shape[1])
        for index, frame_loss in enumerate(generation_losses, start=1):
            status[f'Temporal/frame{index}_gmmt_loss'] = frame_loss.detach().item()
        return loss, status

    def train_direct_query_all(self, data):
        """Supervise each search with a fixed DaSSP image template and query."""
        learned = self.cfg.MODEL.TEMPORAL.MODE == 'learned_query_serial_tmoe'
        expected_supervision = ('learned_query_serial_tmoe_all' if learned else
                                'first_template_query_all')
        if (self.cfg.TRAIN.CLIP_SUPERVISION != expected_supervision or
                self.cfg.DATA.SAMPLER_MODE != 'odtrack_ordered' or
                self.cfg.MODEL.TEMPORAL.MODE not in ('first_template_query', 'learned_query_serial_tmoe') or
                self.cfg.MODEL.GMMT.ENABLED or
                self.cfg.MODEL.TEMPORAL.QUERY_TRANSFER != 'backbone_direct' or
                self.cfg.MODEL.TEMPORAL.IMAGE_TEMPLATE_MODE != 'first_only'):
            raise ValueError('Direct supervision needs the first-template query protocol')
        num_search = self.cfg.DATA.SEARCH.NUMBER
        if num_search not in (2, 4) or len(data['search_images']) != num_search:
            raise ValueError('Direct supervision needs 2 or 4 ordered search frames')
        templates = data['template_images'].reshape(
            1, -1, *data['template_images'].shape[-3:])
        template_boxes = data['template_anno'].reshape(1, -1, 4)
        searches = data['search_images'].reshape(num_search, -1, *data['search_images'].shape[-3:])
        search_boxes = data['search_anno'].reshape(num_search, -1, 4)
        ids = data['template_frame_ids'].reshape(1, -1)
        search_ids = data['search_frame_ids'].reshape(num_search, -1)
        ordered_searches = (search_ids[1:] >= search_ids[:-1]).all()
        if not (bool((ids[0] < search_ids[0]).all()) and bool(ordered_searches)):
            raise ValueError('Ordered sample has a future template or reversed search')
        batch = templates.shape[1]
        network = self.net.module if multigpu.is_multi_gpu(self.net) else self.net
        initializer = network.target_query
        mask = (generate_mask_cond(self.cfg, batch, templates.device, template_boxes[0])
                if self.cfg.MODEL.BACKBONE.CE_LOC else None)
        keep_rate = (adjust_keep_rate(
            data['epoch'], warmup_epochs=self.cfg.TRAIN.CE_START_EPOCH,
            total_epochs=self.cfg.TRAIN.CE_START_EPOCH + self.cfg.TRAIN.CE_WARM_EPOCH,
            ITERS_PER_EPOCH=1, base_keep_rate=self.cfg.MODEL.BACKBONE.CE_KEEP_RATIO[0])
            if self.cfg.MODEL.BACKBONE.CE_LOC else None)
        if learned:
            first_tokens = None
            query = initializer.initial_query(batch)
        else:
            with torch.no_grad():
                first_rgb, first_spectral = network.backbone.first_template_modal_features(templates[0])
            first_tokens = initializer.initial_tokens(first_rgb, first_spectral, template_boxes[0])
            query = first_tokens
        losses, statuses = [], []
        for index in range(num_search):
            output = self.net(
                template=templates[0], search=searches[index],
                ce_template_mask=mask, ce_keep_rate=keep_rate,
                train_data_type=self.settings.train_data_type,
                template_bbox=template_boxes[0],
                state_tokens=query, first_tokens=first_tokens)
            frame_loss, frame_status = self.compute_losses(
                output, {'search_anno': search_boxes[index:index + 1, None]})
            losses.append(frame_loss)
            statuses.append(frame_status)
            if index + 1 < num_search:
                query = (initializer.next_query(output, query) if learned else
                         detached_backbone_query(output, query))
        loss = torch.stack(losses).mean()
        status = {key: sum(item[key] for item in statuses) / num_search
                  for key in ('Loss/giou', 'Loss/l1', 'Loss/location', 'IoU')}
        status.update({'Loss/total': loss.detach().item(),
                       'Loss/track': loss.detach().item(),
                       'Temporal/supervised_frames': float(num_search),
                       'Temporal/unroll_steps': float(num_search - 1),
                       'Temporal/vit_memory_transfers': 0.0,
                       'Temporal/backbone_query_transfers': float(num_search - 1),
                       'Temporal/direct_query_transfers': float(num_search - 1),
                       'Temporal/first_tokens': 0.0 if learned else float(first_tokens.shape[1]),
                       'Temporal/learned_query_tokens': float(query.shape[1]) if learned else 0.0,
                       'Temporal/image_template_count': 1.0,
                       'Temporal/auxiliary_tokens': 0.0,
                       'Temporal/condition_tokens': (float(query.shape[1]) if learned else
                                                     float(first_tokens.shape[1] * 2))})
        for index, item in enumerate(statuses, 1):
            status[f'Temporal/frame{index}_iou'] = item['IoU']
        return loss, status

    def train_layerwise_spectral_query(self, data):
        """Four GT-centered searches; model state and template use predictions.

        Search extraction is independent and uses each current ground-truth box.
        Only the *next-frame dynamic template* uses the current prediction.
        No ground truth or score enters the online state transition.
        """
        if (self.cfg.MODEL.TEMPORAL.MODE != 'layerwise_spectral_query' or
                self.cfg.DATA.SAMPLER_MODE != 'odtrack_ordered' or
                self.cfg.MODEL.TEMPORAL.IMAGE_TEMPLATE_MODE != 'fixed_dynamic' or
                len(data['template_images']) != 1 or len(data['search_images']) != 4):
            raise ValueError('Layerwise supervision needs 1+4 ordered GT-centered crops')
        template_ids = data['template_frame_ids'].reshape(1, -1)
        search_ids = data['search_frame_ids'].reshape(4, -1)
        if not (bool((template_ids[0] < search_ids[0]).all()) and
                bool((search_ids[1:] >= search_ids[:-1]).all())):
            raise ValueError('Layerwise state transfer needs nondecreasing search IDs')
        template = data['template_images'][0].reshape(
            -1, *data['template_images'].shape[-3:])
        template_box = data['template_anno'][0].reshape(-1, 4)
        searches = data['search_images'].reshape(
            4, -1, *data['search_images'].shape[-3:])
        search_boxes = data['search_anno'].reshape(4, -1, 4)
        batch = template.shape[0]
        network = self.net.module if multigpu.is_multi_gpu(self.net) else self.net
        semantic_text = semantic_gate = semantic_prior = semantic_padding = None
        def strings(value):
            if isinstance(value, str):
                return [value]
            return [item for part in value for item in strings(part)]
        if network.semantic_anchor is not None:
            paths = strings(data['semantic_template_path'])
            if len(paths) != batch:
                raise ValueError(f'Expected {batch} first-frame Qwen cache paths, got {len(paths)}')
            if self.cfg.MODEL.SEMANTIC.TOKEN_PRIORS:
                embeddings, text_tokens, text_mask, visual_tokens = load_token_priors(
                    self.cfg.MODEL.SEMANTIC.CACHE_ROOT, paths,
                    self.cfg.MODEL.SEMANTIC.TEXT_DIM, template.device)
                semantic_prior, semantic_padding = network.semantic_anchor.project_prior(
                    text_tokens, text_mask, visual_tokens)
            else:
                embeddings = load_text_vectors(
                    self.cfg.MODEL.SEMANTIC.CACHE_ROOT, paths,
                    self.cfg.MODEL.SEMANTIC.TEXT_DIM, template.device)
            semantic_text, semantic_gate = network.semantic_anchor.prepare(
                template, template_box, embeddings)
            initial_template = network.semantic_anchor.apply_bands(template, semantic_gate)
        else:
            initial_template = template
        with torch.no_grad():
            first_rgb, first_hsi = network.backbone.first_template_modal_features(initial_template)
        anchors, fixed_prototype = network.target_query.initialize(
            first_rgb, first_hsi, template_box)
        if network.semantic_anchor is not None:
            anchors = network.semantic_anchor.condition_queries(anchors, semantic_text)
        states, prototype, dynamic = anchors.detach(), fixed_prototype.detach(), None
        mask = (generate_mask_cond(self.cfg, batch, template.device, template_box)
                if self.cfg.MODEL.BACKBONE.CE_LOC else None)
        keep_rate = (adjust_keep_rate(
            data['epoch'], warmup_epochs=self.cfg.TRAIN.CE_START_EPOCH,
            total_epochs=self.cfg.TRAIN.CE_START_EPOCH + self.cfg.TRAIN.CE_WARM_EPOCH,
            ITERS_PER_EPOCH=1, base_keep_rate=self.cfg.MODEL.BACKBONE.CE_KEEP_RATIO[0])
            if self.cfg.MODEL.BACKBONE.CE_LOC else None)
        losses, statuses, spectral_losses = [], [], []
        dynamic_prior = dynamic_padding = None
        for index in range(4):
            output = self.net(
                template=template, search=searches[index],
                ce_template_mask=mask, ce_keep_rate=keep_rate,
                train_data_type=self.settings.train_data_type,
                layer_states=states, layer_anchors=anchors,
                fixed_prototype=fixed_prototype,
                spectral_prototype=prototype, dynamic_template=dynamic,
                semantic_text=semantic_text, semantic_gate=semantic_gate,
                semantic_prior=semantic_prior, semantic_padding=semantic_padding,
                semantic_dynamic_prior=dynamic_prior,
                semantic_dynamic_padding=dynamic_padding)
            frame_loss, frame_status = self.compute_losses(
                output, {'search_anno': search_boxes[index:index + 1, None]})
            losses.append(frame_loss)
            statuses.append(frame_status)
            if self.cfg.MODEL.SEMANTIC.TOKEN_PRIORS:
                spectral_losses.append(network.semantic_anchor.spectral_discrimination_loss(
                    template, template_box, searches[index], search_boxes[index], semantic_gate))
            if index < 3:
                with torch.no_grad():
                    window = hann2d(torch.tensor([
                        output['score_map'].shape[-2],
                        output['score_map'].shape[-1]])).to(output['score_map'])
                    predicted = network.box_head.cal_bbox(
                        window * output['score_map'],
                        output['size_map'], output['offset_map']).reshape(batch, 4)
                    dynamic = crop_predicted_template(
                        searches[index], predicted,
                        output_size=self.cfg.DATA.TEMPLATE.SIZE,
                        factor=self.cfg.DATA.TEMPLATE.FACTOR)
                    states, prototype = network.target_query.advance(
                        output, fixed_prototype, prototype)
                    if self.qwen_runtime is not None:
                        text_tokens, text_mask, visual_tokens = self.qwen_runtime.observe(
                            template, template_box, searches[index], predicted, paths)
                if self.qwen_runtime is not None:
                    dynamic_prior, dynamic_padding = network.semantic_anchor.project_prior(
                        text_tokens, text_mask, visual_tokens)
                elif self.cfg.MODEL.SEMANTIC.OFFLINE_FRAME_VISUAL:
                    if 'search_rgb_paths' not in data:
                        raise ValueError('Offline Qwen training needs search frame paths')
                    frame_paths = strings(data['search_rgb_paths'][index])
                    if len(frame_paths) != batch:
                        raise ValueError('Offline Qwen frame path batch mismatch')
                    scene_tokens = load_frame_visual(
                        self.cfg.MODEL.SEMANTIC.FRAME_CACHE_ROOT, frame_paths,
                        self.cfg.MODEL.SEMANTIC.TEXT_DIM, template.device)
                    dynamic_prior = network.semantic_anchor.project_frame_visual(scene_tokens)
                    dynamic_padding = None
        loss = torch.stack(losses).mean()
        if spectral_losses:
            spectral_loss = torch.stack(spectral_losses).mean()
            loss = loss + self.cfg.MODEL.SEMANTIC.SPECTRAL_LOSS_WEIGHT * spectral_loss
        status = {key: sum(item[key] for item in statuses) / 4
                  for key in ('Loss/giou', 'Loss/l1', 'Loss/location', 'IoU')}
        status.update({'Loss/total': loss.detach().item(),
                       'Loss/track': torch.stack(losses).mean().detach().item()})
        if spectral_losses:
            status['Loss/spectral_discrimination'] = spectral_loss.detach().item()
        for index, item in enumerate(statuses, 1):
            status[f'Temporal/frame{index}_iou'] = item['IoU']
        return loss, status

    def train_ordered_multi_template_all(self, data):
        """Three GT templates condition four chronological, independently cropped searches."""
        if self.cfg.DATA.SAMPLER_MODE not in ('ordered_multi_template',
                                              'ordered_multi_template_predicted') or \
                self.cfg.MODEL.TEMPORAL.MODE != 'multi_template':
            raise ValueError('Ordered multi-template supervision needs its matching sampler and model')
        if len(data['template_images']) != 3 or len(data['search_images']) != 4:
            raise ValueError('Expected exactly three templates and four searches')
        if 'template_frame_ids' in data:
            ids = data['template_frame_ids'].reshape(3, -1)
            search_ids = data['search_frame_ids'].reshape(4, -1)
            if not (bool((ids[0] <= ids[1]).all()) and bool((ids[1] <= ids[2]).all()) and
                    bool((ids[2] < search_ids[0]).all()) and
                    bool((search_ids[1:] > search_ids[:-1]).all())):
                raise ValueError('Template/search frame chronology was broken')
        if self.cfg.DATA.SAMPLER_MODE == 'ordered_multi_template_predicted':
            if 'search_rgb_paths' not in data or 'template_anno_full' not in data:
                raise ValueError('Prediction-driven training needs complete frame paths and full template boxes')
            return self.train_ordered_multi_template_closed_loop(data)
        templates = data['template_images'].reshape(3, -1, *data['template_images'].shape[-3:])
        template_boxes = data['template_anno'].reshape(3, -1, 4)
        searches = data['search_images'].reshape(4, -1, *data['search_images'].shape[-3:])
        search_boxes = data['search_anno'].reshape(4, -1, 4)
        batch = templates.shape[1]
        mask = (generate_mask_cond(self.cfg, batch, templates.device, template_boxes[0])
                if self.cfg.MODEL.BACKBONE.CE_LOC else None)
        keep_rate = (adjust_keep_rate(
            data['epoch'], warmup_epochs=self.cfg.TRAIN.CE_START_EPOCH,
            total_epochs=self.cfg.TRAIN.CE_START_EPOCH + self.cfg.TRAIN.CE_WARM_EPOCH,
            ITERS_PER_EPOCH=1, base_keep_rate=self.cfg.MODEL.BACKBONE.CE_KEEP_RATIO[0])
            if self.cfg.MODEL.BACKBONE.CE_LOC else None)
        network = self.net.module if multigpu.is_multi_gpu(self.net) else self.net
        context = network.temporal_context
        with torch.no_grad():
            first_rgb, first_spectral = network.backbone.first_template_modal_features(templates[0])
        first_tokens = context.initial_tokens(first_rgb, first_spectral, template_boxes[0])
        auxiliary = network.encode_auxiliary_templates(
            [templates[1], templates[2]], [template_boxes[1], template_boxes[2]])
        query = first_tokens
        predictions, score_maps, generation_losses = [], [], []
        scratch = bool(getattr(self.cfg.MODEL, 'TRAIN_FROM_SCRATCH', False))
        base_predictions, base_score_maps = [], []
        for index in range(4):
            output = self.net(
                template=templates[0], search=searches[index],
                ce_template_mask=mask, ce_keep_rate=keep_rate,
                train_data_type=self.settings.train_data_type,
                template_bbox=template_boxes[0], search_bbox=search_boxes[index],
                state_tokens=query, first_tokens=first_tokens, auxiliary_tokens=auxiliary,
                return_generated_feature=True)
            if 'gmmt_loss' not in output:
                raise RuntimeError(f'Missing GMMT supervision on search {index + 1}')
            predictions.append(output['pred_boxes'])
            score_maps.append(output['score_map'])
            generation_losses.append(output['gmmt_loss'])
            if scratch:
                base_output = network.forward_head_map(
                    network.search_feature_map(output['backbone_feat']), network.box_head)
                base_predictions.append(base_output['pred_boxes'])
                base_score_maps.append(base_output['score_map'])
            with torch.no_grad():
                size = output['score_map'].shape[-1]
                window = hann2d(torch.tensor([size, size])).to(output['score_map'])
                predicted, best_score = network.gmmt_head.cal_bbox(
                    window * output['score_map'], output['size_map'],
                    output['offset_map'], return_score=True)
            query = context.update_tokens(
                query, output['generated_feature'].detach(),
                output['state_search_rgb'].detach(),
                output['state_search_spectral'].detach(),
                predicted.detach().reshape(batch, 4),
                quality=best_score.detach().reshape(batch))
        mean_generation = torch.stack(generation_losses).mean()
        flat_output = {'pred_boxes': torch.cat(predictions, dim=0),
                       'score_map': torch.cat(score_maps, dim=0),
                       'gmmt_loss': mean_generation}
        loss, status = self.compute_losses(
            flat_output, {'search_anno': search_boxes.reshape(1, -1, 4)})
        generated_track = loss - self.cfg.TRAIN.GMMT_LOSS_WEIGHT * mean_generation
        if scratch:
            base_output = {'pred_boxes': torch.cat(base_predictions, dim=0),
                           'score_map': torch.cat(base_score_maps, dim=0)}
            base_loss, base_status = self.compute_losses(
                base_output, {'search_anno': search_boxes.reshape(1, -1, 4)})
            weight = self.cfg.TRAIN.SCRATCH_BASE_LOSS_WEIGHT
            loss = loss + weight * base_loss
            status['Loss/base_track'] = base_loss.detach().item()
            status['Base/IoU'] = base_status['IoU']
            status['Loss/total'] = loss.detach().item()
            generated_track = generated_track + weight * base_loss
        status['Loss/track'] = generated_track.detach().item()
        status['Temporal/supervised_frames'] = 4.0
        status['Temporal/gmmt_supervised_frames'] = 4.0
        status['Temporal/unroll_steps'] = 3.0
        status['Temporal/first_tokens'] = float(first_tokens.shape[1])
        status['Temporal/auxiliary_tokens'] = float(sum(tokens.shape[1] for tokens in auxiliary))
        status['Temporal/condition_tokens'] = float(first_tokens.shape[1] * 3)
        for index, frame_loss in enumerate(generation_losses, start=1):
            status[f'Temporal/frame{index}_gmmt_loss'] = frame_loss.detach().item()
        return loss, status

    def train_ordered_multi_template_closed_loop(self, data):
        """Unroll four frames with each next search centered on the prior prediction.

        Auxiliary templates remain labeled here, so this isolates search-crop
        feedback from the separate image-history decision. A crop without the
        target receives presence/absence supervision instead of box regression.
        """
        templates = data['template_images'].reshape(3, -1, *data['template_images'].shape[-3:])
        template_boxes = data['template_anno'].reshape(3, -1, 4)
        full_template_boxes = data['template_anno_full'].reshape(3, -1, 4).detach().cpu()
        full_ground_truth = [data['search_anno'][index].reshape(-1, 4).detach().cpu()
                             for index in range(4)]
        batch = templates.shape[1]
        mask = (generate_mask_cond(self.cfg, batch, templates.device, template_boxes[0])
                if self.cfg.MODEL.BACKBONE.CE_LOC else None)
        keep_rate = (adjust_keep_rate(
            data['epoch'], warmup_epochs=self.cfg.TRAIN.CE_START_EPOCH,
            total_epochs=self.cfg.TRAIN.CE_START_EPOCH + self.cfg.TRAIN.CE_WARM_EPOCH,
            ITERS_PER_EPOCH=1, base_keep_rate=self.cfg.MODEL.BACKBONE.CE_KEEP_RATIO[0])
            if self.cfg.MODEL.BACKBONE.CE_LOC else None)
        network = self.net.module if multigpu.is_multi_gpu(self.net) else self.net
        context = network.temporal_context
        with torch.no_grad():
            first_rgb, first_spectral = network.backbone.first_template_modal_features(templates[0])
        first_tokens = context.initial_tokens(first_rgb, first_spectral, template_boxes[0])
        auxiliary = network.encode_auxiliary_templates(
            [templates[1], templates[2]], [template_boxes[1], template_boxes[2]])
        query = first_tokens
        losses, statuses, generation_losses, presence = [], [], [], []
        scratch = bool(getattr(self.cfg.MODEL, 'TRAIN_FROM_SCRATCH', False))
        base_losses, base_ious = [], []
        previous = None
        geometry = None

        for index in range(4):
            frames = self._load_search_frames(data, index, batch)
            if index == 0:
                # z2 is the last available labeled observation before x0.
                extract_boxes = full_template_boxes[2]
            else:
                with torch.no_grad():
                    size = previous['score_map'].shape[-1]
                    window = hann2d(torch.tensor([size, size])).to(previous['score_map'])
                    predicted, score = network.gmmt_head.cal_bbox(
                        window * previous['score_map'], previous['size_map'],
                        previous['offset_map'], return_score=True)
                    predicted = predicted.detach().reshape(batch, 4)
                    score = score.detach().reshape(batch)
                    extract_boxes = self._prediction_to_full(predicted, geometry)
                query = context.update_tokens(
                    query, previous['generated_feature'].detach(),
                    previous['state_search_rgb'].detach(),
                    previous['state_search_spectral'].detach(),
                    predicted, quality=score)
            search, label, geometry, present = self._crop_search_from_prediction(
                frames, extract_boxes, full_ground_truth[index],
                self.cfg.DATA.SEARCH.FACTOR, self.cfg.DATA.SEARCH.SIZE,
                templates.device)
            previous = self.net(
                template=templates[0], search=search,
                ce_template_mask=mask, ce_keep_rate=keep_rate,
                train_data_type=self.settings.train_data_type,
                template_bbox=template_boxes[0], search_bbox=label,
                search_target_present=present,
                state_tokens=query, first_tokens=first_tokens,
                auxiliary_tokens=auxiliary, return_generated_feature=True)
            if 'gmmt_loss' not in previous:
                raise RuntimeError(f'Missing GMMT supervision on search {index + 1}')
            frame_loss, frame_status = self.compute_losses(
                previous, {'search_anno': label[None, None],
                           'search_target_present': present})
            losses.append(frame_loss)
            statuses.append(frame_status)
            generation_losses.append(previous['gmmt_loss'])
            presence.append(present.float().mean().detach())
            if scratch:
                base_output = network.forward_head_map(
                    network.search_feature_map(previous['backbone_feat']), network.box_head)
                base_loss, base_status = self.compute_losses(
                    base_output, {'search_anno': label[None, None],
                                  'search_target_present': present})
                base_losses.append(base_loss)
                base_ious.append(base_status['IoU'])

        loss = torch.stack(losses).mean()
        if scratch:
            mean_base = torch.stack(base_losses).mean()
            loss = loss + self.cfg.TRAIN.SCRATCH_BASE_LOSS_WEIGHT * mean_base
        status = {key: sum(item[key] for item in statuses) / 4
                  for key in ('Loss/giou', 'Loss/l1', 'Loss/location', 'IoU',
                              'Loss/gmmt')}
        status['Loss/total'] = loss.detach().item()
        status['Loss/track'] = (loss - self.cfg.TRAIN.GMMT_LOSS_WEIGHT *
                                torch.stack(generation_losses).mean()).detach().item()
        if scratch:
            status['Loss/base_track'] = mean_base.detach().item()
            status['Base/IoU'] = sum(base_ious) / 4
        status['Temporal/supervised_frames'] = 4.0
        status['Temporal/gmmt_supervised_frames'] = 4.0
        status['Temporal/unroll_steps'] = 3.0
        status['Temporal/first_tokens'] = float(first_tokens.shape[1])
        status['Temporal/auxiliary_tokens'] = float(sum(tokens.shape[1] for tokens in auxiliary))
        status['Temporal/condition_tokens'] = float(first_tokens.shape[1] * 3)
        status['ClosedLoop/target_present'] = torch.stack(presence).mean().item()
        for index, (item, frame_loss, present) in enumerate(
                zip(statuses, generation_losses, presence), start=1):
            status[f'ClosedLoop/frame{index}_present'] = present.item()
            status[f'ClosedLoop/frame{index}_iou'] = item['IoU']
            status[f'Temporal/frame{index}_gmmt_loss'] = frame_loss.detach().item()
        return loss, status

    def forward_pass(self, data):
        if self.cfg.MODEL.TEMPORAL.MODE == 'spatiotemporal':
            return self.forward_spatiotemporal_pair(data)
        if self.cfg.MODEL.TEMPORAL.MODE != "none":
            return self.forward_temporal_pair(data)
        # Standard single-frame path.
        assert len(data['template_images']) == 1
        assert len(data['search_images']) == 1

        template_list = []
        for i in range(self.settings.num_template):
            template_img_i = data['template_images'][i].view(-1,
                                                             *data['template_images'].shape[2:]) 
            if len(template_img_i.size()) == 5:
                out_B,in_B,H,W,C = template_img_i.size()
                template_list.append(template_img_i.view(-1,H, W, C))


        search_img = data['search_images'][0].view(-1, *data['search_images'].shape[2:]) 
        if len(search_img.size()) == 5:
            out_B,in_B,H,W,C = search_img.size()
            search_img = search_img.view(-1,H, W, C)

        if len(data['template_anno'][0].size()) == 3:
            out_B, in_B, num = data['template_anno'][0].size()

        box_mask_z = None
        ce_keep_rate = None
        if self.cfg.MODEL.BACKBONE.CE_LOC:
            if len(data['template_anno'][0].size()) == 3:
                out_B, in_B, num = data['template_anno'][0].size()
                box_mask_z = generate_mask_cond(self.cfg, template_list[0].shape[0], template_list[0].device,
                                        data['template_anno'][0].view(-1, num))
            else:
                box_mask_z = generate_mask_cond(self.cfg, template_list[0].shape[0], template_list[0].device,
                                        data['template_anno'][0])

            ce_start_epoch = self.cfg.TRAIN.CE_START_EPOCH
            ce_warm_epoch = self.cfg.TRAIN.CE_WARM_EPOCH
            ce_keep_rate = adjust_keep_rate(data['epoch'], warmup_epochs=ce_start_epoch,
                                                total_epochs=ce_start_epoch + ce_warm_epoch,
                                                ITERS_PER_EPOCH=1,
                                                base_keep_rate=self.cfg.MODEL.BACKBONE.CE_KEEP_RATIO[0])

        if len(template_list) == 1:
            template_list = template_list[0]

        out_dict = self.net(template=template_list,
                            search=search_img,
                            ce_template_mask=box_mask_z,
                            ce_keep_rate=ce_keep_rate,
                            return_last_attn=False,
                            train_data_type=self.settings.train_data_type,
                            template_bbox=data['template_anno'][0].reshape(-1, 4),
                            search_bbox=data['search_anno'][0].reshape(-1, 4),
                            prev_search_tokens=data.get('prev_search_tokens'))

        return out_dict

    def forward_temporal_pair(self, data):
        """Unroll two ordered searches; history is cropped from prediction 1."""
        if len(data['template_images']) != 1 or len(data['search_images']) != 2:
            raise ValueError("Temporal training requires one first template and two ordered searches")
        template = data['template_images'][0].reshape(-1, *data['template_images'].shape[-3:])
        first = data['search_images'][0].reshape(-1, *data['search_images'].shape[-3:])
        second = data['search_images'][1].reshape(-1, *data['search_images'].shape[-3:])
        first_box = data['template_anno'][0].reshape(-1, 4)
        mask = (generate_mask_cond(self.cfg, template.shape[0], template.device, first_box)
                if self.cfg.MODEL.BACKBONE.CE_LOC else None)
        if self.cfg.MODEL.TEMPORAL.MODE == 'first_only':
            return self.net(template=template, search=second, ce_template_mask=mask,
                            train_data_type=self.settings.train_data_type,
                            template_bbox=first_box,
                            search_bbox=data['search_anno'][1].reshape(-1, 4))
        with torch.no_grad():
            previous = self.net(template=template, search=first,
                                ce_template_mask=mask, train_data_type=self.settings.train_data_type,
                                template_bbox=first_box, infer_for_context=True,
                                return_generated_feature=True)
            predicted = previous['pred_boxes'][:, 0].detach().clone()
            batch = predicted.shape[0]
            wrong = torch.rand(batch, device=predicted.device) < 0.15
            predicted[:, :2] += torch.randn_like(predicted[:, :2]) * predicted[:, 2:4] * 0.18
            predicted[:, 2:4] *= torch.exp(torch.randn_like(predicted[:, 2:4]) * 0.10)
            predicted[wrong, :2] += (torch.rand(wrong.sum(), 2, device=predicted.device) * 2 - 1) * 0.45
            predicted[:, :2].clamp_(0.02, 0.98)
            predicted[:, 2:4].clamp_(0.01, 0.98)
            history, history_box = crop_predicted_history(
                first, predicted, output_size=self.cfg.DATA.TEMPLATE.SIZE,
                factor=self.cfg.DATA.TEMPLATE.FACTOR)
            state = (self.net.module if multigpu.is_multi_gpu(self.net) else self.net).temporal_context
            token = (state.state_from_feature(previous['generated_feature'], predicted)
                     if self.cfg.MODEL.TEMPORAL.MODE == 'history_state' else None)
        result = self.net(template=template, search=second,
                          ce_template_mask=mask, train_data_type=self.settings.train_data_type,
                          template_bbox=first_box, search_bbox=data['search_anno'][1].reshape(-1, 4),
                          history_template=history, history_bbox=history_box,
                          history_quality=first.new_ones(batch), state_token=token)
        result['temporal_wrong_history_rate'] = wrong.float().mean().detach()
        return result

    def forward_spatiotemporal_pair(self, data):
        """Unroll a contiguous clip; train through repeated target-token updates."""
        if 'search_rgb_paths' in data:
            return self.forward_spatiotemporal_predicted(data)
        if len(data['template_images']) != 1 or len(data['search_images']) < 2:
            raise ValueError('Spatiotemporal training needs one template and ordered searches')
        template = data['template_images'][0].reshape(-1, *data['template_images'].shape[-3:])
        searches = [data['search_images'][i].reshape(-1, *data['search_images'].shape[-3:])
                    for i in range(len(data['search_images']))]
        search_boxes = [data['search_anno'][i].reshape(-1, 4)
                        for i in range(len(data['search_anno']))]
        first_box = data['template_anno'][0].reshape(-1, 4)
        mask = (generate_mask_cond(self.cfg, template.shape[0], template.device, first_box)
                if self.cfg.MODEL.BACKBONE.CE_LOC else None)
        network = self.net.module if multigpu.is_multi_gpu(self.net) else self.net
        context = network.temporal_context
        with torch.no_grad():
            previous = self.net(template=template, search=searches[0],
                                ce_template_mask=mask, train_data_type=self.settings.train_data_type,
                                template_bbox=first_box, infer_for_context=True,
                                return_generated_feature=True)
        tokens = context.initial_tokens(
            previous['state_template_rgb'].detach(),
            previous['state_template_spectral'].detach(), first_box)
        for index in range(1, len(searches)):
            with torch.no_grad():
                feature_size = previous['score_map'].shape[-1]
                window = hann2d(torch.tensor([feature_size, feature_size])).to(
                    previous['score_map'])
                predicted, best_score = network.gmmt_head.cal_bbox(
                    window * previous['score_map'], previous['size_map'],
                    previous['offset_map'], return_score=True)
                predicted = predicted.detach().clone()
                best_score = best_score.detach().reshape(-1)
                batch = predicted.shape[0]
                wrong = torch.rand(batch, device=predicted.device) < 0.15
                predicted[:, :2] += torch.randn_like(predicted[:, :2]) * predicted[:, 2:4] * 0.18
                predicted[:, 2:4] *= torch.exp(torch.randn_like(predicted[:, 2:4]) * 0.10)
                predicted[wrong, :2] += (torch.rand(wrong.sum(), 2, device=predicted.device) * 2 - 1) * 0.45
                predicted[:, :2].clamp_(0.02, 0.98)
                predicted[:, 2:4].clamp_(0.01, 0.98)
                quality_target = box_iou(
                    box_cxcywh_to_xyxy(predicted.float()).clamp(0, 1),
                    box_xywh_to_xyxy(search_boxes[index - 1].float()).clamp(0, 1))[0].clamp(0, 1)
                history, history_box = crop_predicted_history(
                    searches[index - 1], predicted,
                    output_size=self.cfg.DATA.TEMPLATE.SIZE,
                    factor=self.cfg.DATA.TEMPLATE.FACTOR)

            # Backbone observations are detached, but the small GRU state is
            # differentiated through every preceding frame in the clip.
            tokens = context.update_tokens(
                tokens, previous['generated_feature'].detach(),
                previous['state_search_rgb'].detach(),
                previous['state_search_spectral'].detach(), predicted,
                quality=best_score)
            forward_args = dict(
                template=template, search=searches[index],
                ce_template_mask=mask, train_data_type=self.settings.train_data_type,
                template_bbox=first_box, history_template=history,
                history_bbox=history_box, history_quality=best_score,
                state_tokens=tokens)
            if index == len(searches) - 1:
                result = self.net(**forward_args, search_bbox=search_boxes[index])
                result['temporal_quality_target'] = quality_target
                result['temporal_quality_iou'] = quality_target.mean().detach()
                result['temporal_wrong_history_rate'] = wrong.float().mean().detach()
                result['temporal_unroll_steps'] = len(searches) - 1
                return result
            with torch.no_grad():
                previous = self.net(**{**forward_args, 'state_tokens': tokens.detach()},
                                    infer_for_context=True, return_generated_feature=True)
        raise RuntimeError('Spatiotemporal unroll produced no training frame')

    def _load_search_frames(self, data, index, batch):
        domain = data['search_domain'][0]
        return [HSI3D.load_frame_paths(data['search_rgb_paths'][index][i][0],
                                       data['search_hsi_paths'][index][i][0], domain,
                                       rgb_order=self.cfg.DATA.FALSE_COLOR_ORDER == 'RGB')
                for i in range(batch)]

    def _crop_search_from_prediction(self, frames, extract_boxes, target_boxes,
                                     factor, output_size, device):
        """Crop complete frames by predicted full-image xywh boxes."""
        patches, labels, geometry, present = [], [], [], []
        mean = self.cfg.DATA.MEAN
        std = self.cfg.DATA.STD
        for frame, extract, target in zip(frames, extract_boxes.cpu(), target_boxes.cpu()):
            height, width = frame.shape[:2]
            box = extract.float().clone()
            box[2:].clamp_(min=1.0, max=float(max(height, width)))
            box[0] = (box[0] + 0.5 * box[2]).clamp(0, width - 1) - 0.5 * box[2]
            box[1] = (box[1] + 0.5 * box[3]).clamp(0, height - 1) - 0.5 * box[3]
            crop, resize, _ = prutils.sample_target(
                frame, box, factor, output_sz=output_size)
            crop_size = math.ceil(math.sqrt(float(box[2] * box[3])) * factor)
            x1 = round(float(box[0] + 0.5 * box[2]) - 0.5 * crop_size)
            y1 = round(float(box[1] + 0.5 * box[3]) - 0.5 * crop_size)
            geometry.append((x1, y1, crop_size))
            label = prutils.transform_image_to_crop(
                target.float(), box, resize,
                torch.tensor([output_size, output_size]), normalize=True)
            labels.append(label)
            x, y, w, h = label.tolist()
            intersection = max(0.0, min(1.0, x + w) - max(0.0, x)) * \
                           max(0.0, min(1.0, y + h) - max(0.0, y))
            present.append(intersection / max(w * h, 1e-8) >= 0.1)
            tensor = torch.from_numpy(crop.transpose(2, 0, 1).copy()).float().div_(255)
            channels = tensor.shape[0]
            repeats = math.ceil(channels / len(mean))
            means = tensor.new_tensor((list(mean) * repeats)[:channels])[:, None, None]
            stds = tensor.new_tensor((list(std) * repeats)[:channels])[:, None, None]
            patches.append((tensor - means) / stds)
        return (torch.stack(patches).to(device, non_blocking=True),
                torch.stack(labels).to(device), geometry,
                torch.tensor(present, device=device, dtype=torch.bool))

    @staticmethod
    def _prediction_to_full(predicted, geometry):
        full = predicted.detach().float().cpu().clone()
        for box, (x1, y1, crop_size) in zip(full, geometry):
            box[0] = x1 + box[0] * crop_size - 0.5 * box[2] * crop_size
            box[1] = y1 + box[1] * crop_size - 0.5 * box[3] * crop_size
            box[2:] *= crop_size
        return full

    def forward_spatiotemporal_predicted(self, data):
        """Use each prediction to crop the next original search frame."""
        if len(data['template_images']) != 1 or len(data['search_images']) < 2:
            raise ValueError('Prediction-driven training needs one template and ordered searches')
        template = data['template_images'][0].reshape(-1, *data['template_images'].shape[-3:])
        batch = template.shape[0]
        first_box = data['template_anno'][0].reshape(-1, 4)
        template_full = data['template_anno_full'][0].reshape(-1, 4).detach().cpu()
        full_ground_truth = [data['search_anno'][i].reshape(-1, 4).detach().cpu()
                             for i in range(len(data['search_anno']))]
        mask = (generate_mask_cond(self.cfg, batch, template.device, first_box)
                if self.cfg.MODEL.BACKBONE.CE_LOC else None)
        network = self.net.module if multigpu.is_multi_gpu(self.net) else self.net
        context = network.temporal_context
        processed_labels = []
        current_frames = self._load_search_frames(data, 0, batch)
        search, label, geometry, present = self._crop_search_from_prediction(
            current_frames, template_full, full_ground_truth[0],
            self.cfg.DATA.SEARCH.FACTOR, self.cfg.DATA.SEARCH.SIZE, template.device)
        processed_labels.append(label)
        with torch.no_grad():
            previous = self.net(template=template, search=search,
                                ce_template_mask=mask, train_data_type=self.settings.train_data_type,
                                template_bbox=first_box, infer_for_context=True,
                                return_generated_feature=True)
        tokens = context.initial_tokens(
            previous['state_template_rgb'].detach(),
            previous['state_template_spectral'].detach(), first_box)
        for index in range(1, len(full_ground_truth)):
            with torch.no_grad():
                feature_size = previous['score_map'].shape[-1]
                window = hann2d(torch.tensor([feature_size, feature_size])).to(
                    previous['score_map'])
                predicted, best_score = network.gmmt_head.cal_bbox(
                    window * previous['score_map'], previous['size_map'],
                    previous['offset_map'], return_score=True)
                predicted = predicted.detach().clone()
                best_score = best_score.detach().reshape(-1)
                wrong = torch.rand(batch, device=predicted.device) < 0.15
                predicted[:, :2] += torch.randn_like(predicted[:, :2]) * predicted[:, 2:4] * 0.18
                predicted[:, 2:4] *= torch.exp(torch.randn_like(predicted[:, 2:4]) * 0.10)
                predicted[wrong, :2] += (torch.rand(wrong.sum(), 2, device=predicted.device) * 2 - 1) * 0.45
                predicted[:, :2].clamp_(0.02, 0.98)
                predicted[:, 2:4].clamp_(0.01, 0.98)
                quality_target = box_iou(
                    box_cxcywh_to_xyxy(predicted.float()).clamp(0, 1),
                    box_xywh_to_xyxy(processed_labels[-1].float()).clamp(0, 1))[0].clamp(0, 1)
                predicted_full = self._prediction_to_full(predicted, geometry)
                history, history_box, _, _ = self._crop_search_from_prediction(
                    current_frames, predicted_full, predicted_full,
                    self.cfg.DATA.TEMPLATE.FACTOR, self.cfg.DATA.TEMPLATE.SIZE,
                    template.device)

            tokens = context.update_tokens(
                tokens, previous['generated_feature'].detach(),
                previous['state_search_rgb'].detach(),
                previous['state_search_spectral'].detach(), predicted,
                quality=best_score)
            next_frames = self._load_search_frames(data, index, batch)
            search, label, next_geometry, present = self._crop_search_from_prediction(
                next_frames, predicted_full, full_ground_truth[index],
                self.cfg.DATA.SEARCH.FACTOR, self.cfg.DATA.SEARCH.SIZE, template.device)
            processed_labels.append(label)
            forward_args = dict(
                template=template, search=search,
                ce_template_mask=mask, train_data_type=self.settings.train_data_type,
                template_bbox=first_box, history_template=history,
                history_bbox=history_box, history_quality=best_score,
                state_tokens=tokens)
            if index == len(full_ground_truth) - 1:
                data['search_anno'] = torch.stack(processed_labels).reshape_as(data['search_anno'])
                data['search_target_present'] = present
                result = self.net(**forward_args, search_bbox=label,
                                  search_target_present=present)
                result['temporal_quality_target'] = quality_target
                result['temporal_quality_iou'] = quality_target.mean().detach()
                result['temporal_wrong_history_rate'] = wrong.float().mean().detach()
                result['temporal_unroll_steps'] = len(full_ground_truth) - 1
                return result
            with torch.no_grad():
                previous = self.net(**{**forward_args, 'state_tokens': tokens.detach()},
                                    infer_for_context=True, return_generated_feature=True)
            current_frames, geometry = next_frames, next_geometry
        raise RuntimeError('Prediction-driven unroll produced no training frame')

    def train_predicted_clip_all_frames(self, data, supervision):
        """Supervise each predicted search view while unrolling target tokens."""
        if supervision not in ('track_all', 'track_and_gmmt_all'):
            raise ValueError(f'Unknown clip supervision: {supervision}')
        num_frames = len(data['search_images'])
        if len(data['template_images']) != 1 or num_frames < 2:
            raise ValueError('All-frame supervision needs one template and multiple searches')
        weights = tuple(float(weight) for weight in self.cfg.TRAIN.CLIP_LOSS_WEIGHTS)
        if len(weights) != num_frames or any(weight <= 0 for weight in weights):
            raise ValueError('CLIP_LOSS_WEIGHTS must give a positive weight to every search frame')
        template = data['template_images'][0].reshape(-1, *data['template_images'].shape[-3:])
        batch = template.shape[0]
        first_box = data['template_anno'][0].reshape(-1, 4)
        template_full = data['template_anno_full'][0].reshape(-1, 4).detach().cpu()
        full_gt = [data['search_anno'][index].reshape(-1, 4).detach().cpu()
                   for index in range(num_frames)]
        mask = (generate_mask_cond(self.cfg, batch, template.device, first_box)
                if self.cfg.MODEL.BACKBONE.CE_LOC else None)
        network = self.net.module if multigpu.is_multi_gpu(self.net) else self.net
        context = network.temporal_context
        losses, statuses, labels = [], [], []

        def supervise(output, target, target_present, index, quality_target=None,
                      wrong_history=None):
            expect_gmmt = supervision == 'track_and_gmmt_all' or index == num_frames - 1
            if ('gmmt_loss' in output) != expect_gmmt:
                raise RuntimeError(f'Unexpected GMMT supervision on search frame {index + 1}')
            if quality_target is not None:
                output['temporal_quality_target'] = quality_target
                output['temporal_quality_iou'] = quality_target.mean().detach()
                output['temporal_wrong_history_rate'] = wrong_history.float().mean().detach()
                output['temporal_unroll_steps'] = num_frames - 1
            step_data = {'search_anno': target[None, None],
                         'search_target_present': target_present}
            _, status, components = self.compute_losses(
                output, step_data, return_components=True)
            losses.append(components)
            statuses.append(status)
            labels.append(target)

        current_frames = self._load_search_frames(data, 0, batch)
        search, label, geometry, present = self._crop_search_from_prediction(
            current_frames, template_full, full_gt[0],
            self.cfg.DATA.SEARCH.FACTOR, self.cfg.DATA.SEARCH.SIZE, template.device)
        previous = self.net(
            template=template, search=search, ce_template_mask=mask,
            train_data_type=self.settings.train_data_type,
            template_bbox=first_box, search_bbox=label,
            search_target_present=present,
            tracking_only=supervision == 'track_all',
            return_generated_feature=True)
        supervise(previous, label, present, 0)
        tokens = context.initial_tokens(
            previous['state_template_rgb'].detach(),
            previous['state_template_spectral'].detach(), first_box)

        for index in range(1, num_frames):
            with torch.no_grad():
                feature_size = previous['score_map'].shape[-1]
                window = hann2d(torch.tensor([feature_size, feature_size])).to(
                    previous['score_map'])
                predicted, best_score = network.gmmt_head.cal_bbox(
                    window * previous['score_map'], previous['size_map'],
                    previous['offset_map'], return_score=True)
                predicted = predicted.detach().clone()
                best_score = best_score.detach().reshape(-1)
                wrong = torch.rand(batch, device=predicted.device) < 0.15
                predicted[:, :2] += torch.randn_like(predicted[:, :2]) * predicted[:, 2:4] * 0.18
                predicted[:, 2:4] *= torch.exp(torch.randn_like(predicted[:, 2:4]) * 0.10)
                predicted[wrong, :2] += (torch.rand(wrong.sum(), 2, device=predicted.device) * 2 - 1) * 0.45
                predicted[:, :2].clamp_(0.02, 0.98)
                predicted[:, 2:4].clamp_(0.01, 0.98)
                quality_target = box_iou(
                    box_cxcywh_to_xyxy(predicted.float()).clamp(0, 1),
                    box_xywh_to_xyxy(labels[-1].float()).clamp(0, 1))[0].clamp(0, 1)
                predicted_full = self._prediction_to_full(predicted, geometry)
                history, history_box, _, _ = self._crop_search_from_prediction(
                    current_frames, predicted_full, predicted_full,
                    self.cfg.DATA.TEMPLATE.FACTOR, self.cfg.DATA.TEMPLATE.SIZE,
                    template.device)

            tokens = context.update_tokens(
                tokens, previous['generated_feature'].detach(),
                previous['state_search_rgb'].detach(),
                previous['state_search_spectral'].detach(), predicted,
                quality=best_score)
            next_frames = self._load_search_frames(data, index, batch)
            search, label, next_geometry, present = self._crop_search_from_prediction(
                next_frames, predicted_full, full_gt[index],
                self.cfg.DATA.SEARCH.FACTOR, self.cfg.DATA.SEARCH.SIZE, template.device)
            previous = self.net(
                template=template, search=search, ce_template_mask=mask,
                train_data_type=self.settings.train_data_type,
                template_bbox=first_box, history_template=history,
                history_bbox=history_box, history_quality=best_score,
                state_tokens=tokens, search_bbox=label,
                search_target_present=present,
                tracking_only=(supervision == 'track_all' and index < num_frames - 1),
                return_generated_feature=True)
            supervise(previous, label, present, index, quality_target, wrong)
            current_frames, geometry = next_frames, next_geometry

        total_weight = sum(weights)
        track = sum(weight * parts['track'] for weight, parts in zip(weights, losses)) / total_weight
        quality_weight = sum(weights[1:])
        quality = (sum(weight * parts['quality'] for weight, parts in
                       zip(weights[1:], losses[1:])) / quality_weight)
        generated_steps = list(range(num_frames) if supervision == 'track_and_gmmt_all'
                               else [num_frames - 1])
        generated_weight = sum(weights[index] for index in generated_steps)
        generation = sum(weights[index] * losses[index]['gmmt'] for index in
                         generated_steps) / generated_weight
        total = (track + self.cfg.TRAIN.GMMT_LOSS_WEIGHT * generation +
                 self.cfg.TRAIN.TEMPORAL_QUALITY_WEIGHT * quality)

        status = {
            'Loss/total': total.detach().item(),
            'Loss/track': track.detach().item(),
            'Loss/gmmt': generation.detach().item(),
            'Loss/temporal_quality': quality.detach().item(),
            'Temporal/supervised_frames': float(num_frames),
            'Temporal/gmmt_supervised_frames': float(len(generated_steps)),
            'Temporal/unroll_steps': float(num_frames - 1),
        }
        for key in ('Loss/giou', 'Loss/l1', 'Loss/location', 'IoU',
                    'Temporal/search_target_present'):
            status[key] = sum(weight * item.get(key, 0.0) for weight, item in
                              zip(weights, statuses)) / total_weight
        for key in ('Temporal/history_reliability', 'Temporal/quality_target_iou',
                    'Temporal/wrong_history_rate'):
            status[key] = sum(weight * item.get(key, 0.0) for weight, item in
                              zip(weights[1:], statuses[1:])) / quality_weight
        for index, item in enumerate(statuses):
            status[f'Temporal/frame{index + 1}_iou'] = item['IoU']
            status[f'Temporal/frame{index + 1}_present'] = item['Temporal/search_target_present']
            status[f'Temporal/frame{index + 1}_track_loss'] = losses[index]['track'].detach().item()
            if 'Loss/gmmt' in item:
                status[f'Temporal/frame{index + 1}_gmmt_loss'] = item['Loss/gmmt']
        return total, status

    def compute_losses(self, pred_dict, gt_dict, return_status=True,
                       return_components=False):
        # gt gaussian map
        if len(gt_dict['search_anno'][-1].size()) == 3:
            out_B, in_B, num = gt_dict['search_anno'][-1].size()
            gt_bbox = gt_dict['search_anno'][-1].view(-1, num) 
        else:
            gt_bbox = gt_dict['search_anno'][-1]
        present = gt_dict.get('search_target_present')
        heatmap_boxes = gt_dict['search_anno']
        if present is not None:
            heatmap_boxes = heatmap_boxes.clone()
            heatmap_boxes[:-1] = heatmap_boxes.new_tensor([0.495, 0.495, 0.01, 0.01])
            heatmap_boxes[-1].reshape(-1, 4)[~present.reshape(-1).bool()] = \
                heatmap_boxes.new_tensor([0.495, 0.495, 0.01, 0.01])
        gt_gaussian_maps = generate_heatmap(heatmap_boxes, self.cfg.DATA.SEARCH.SIZE, self.cfg.MODEL.BACKBONE.STRIDE)
        gt_gaussian_maps = gt_gaussian_maps[-1].unsqueeze(1) 
        if present is not None:
            gt_gaussian_maps[~present.reshape(-1).bool()] = 0

        # Get boxes
        pred_boxes = pred_dict['pred_boxes']
        if torch.isnan(pred_boxes).any():
            raise ValueError("Network outputs is NAN! Stop Training")
        num_queries = pred_boxes.size(1)
        pred_boxes_vec = box_cxcywh_to_xyxy(pred_boxes).view(-1, 4) 
        gt_boxes_vec = box_xywh_to_xyxy(gt_bbox)[:, None, :].repeat((1, num_queries, 1)).view(-1, 4).clamp(min=0.0,
                                                                                                           max=1.0) 
        if present is not None:
            present = present.reshape(-1).bool()
            query_present = present[:, None].expand(-1, num_queries).reshape(-1)
        else:
            query_present = None
        # compute giou and iou
        try:
            if query_present is not None and not bool(query_present.any()):
                giou_loss = pred_boxes_vec.sum() * 0
                iou = pred_boxes_vec.new_zeros(())
            else:
                giou_loss, iou = self.objective['giou'](
                    pred_boxes_vec if query_present is None else pred_boxes_vec[query_present],
                    gt_boxes_vec if query_present is None else gt_boxes_vec[query_present])
        except Exception:
            giou_loss = pred_boxes_vec.new_zeros(())
            iou = pred_boxes_vec.new_zeros(())
        # compute l1 loss
        if query_present is not None and not bool(query_present.any()):
            l1_loss = pred_boxes_vec.sum() * 0
        else:
            l1_loss = self.objective['l1'](
                pred_boxes_vec if query_present is None else pred_boxes_vec[query_present],
                gt_boxes_vec if query_present is None else gt_boxes_vec[query_present])
        # compute location loss
        if 'score_map' in pred_dict:
            if present is None:
                location_loss = self.objective['focal'](pred_dict['score_map'], gt_gaussian_maps)
            else:
                valid_count = int(present.sum().item())
                absent_count = present.numel() - valid_count
                location_loss = pred_dict['score_map'].sum() * 0
                if valid_count:
                    location_loss = location_loss + valid_count * self.objective['focal'](
                        pred_dict['score_map'][present], gt_gaussian_maps[present])
                if absent_count:
                    # The tracker should suppress an empty crop rather than
                    # receive no classification gradient after drift.
                    negative = self.objective['focal'](
                        pred_dict['score_map'][~present], gt_gaussian_maps[~present])
                    location_loss = location_loss + negative
                location_loss = location_loss / present.numel()
        else:
            location_loss = torch.tensor(0.0, device=l1_loss.device)
        # weighted sum
        track_loss = (self.loss_weight['giou'] * giou_loss +
                      self.loss_weight['l1'] * l1_loss +
                      self.loss_weight['focal'] * location_loss)
        loss = track_loss
        diffusion_loss = pred_dict.get('loss_diff')
        if diffusion_loss is not None:
            diffusion_weight = float(getattr(self.cfg.MODEL.ANTI_OVERFIT, 'DIFF_LOSS_WEIGHT',
                                             getattr(self.cfg.MODEL.DIFFUSION, 'LOSS_WEIGHT', 0.5)))
            loss = loss + diffusion_weight * diffusion_loss
        track_component = track_loss + (
            diffusion_weight * diffusion_loss if diffusion_loss is not None else 0.0)
        generation_loss = pred_dict.get('gmmt_loss')
        if generation_loss is not None:
            loss = loss + self.cfg.TRAIN.GMMT_LOSS_WEIGHT * generation_loss
        quality_loss = None
        if 'temporal_quality_target' in pred_dict:
            with torch.autocast(device_type=pred_boxes.device.type, enabled=False):
                quality_loss = F.binary_cross_entropy(
                    pred_dict['temporal_reliability'].float(),
                    pred_dict['temporal_quality_target'].float())
            loss = loss + self.cfg.TRAIN.TEMPORAL_QUALITY_WEIGHT * quality_loss
        moe_lb = pred_dict.get('loss_moe_lb')
        if moe_lb is not None:
            loss = loss + moe_lb
        if return_status:
            # status for log
            mean_iou = iou.detach().mean()
            status = {"Loss/total": loss.item(),
                      "Loss/giou": giou_loss.item(),
                      "Loss/l1": l1_loss.item(),
                      "Loss/location": location_loss.item(),
                      "IoU": mean_iou.item()}
            if diffusion_loss is not None:
                status['Loss/diff'] = diffusion_loss.detach().item()
            if moe_lb is not None:
                status['Loss/moe_lb'] = moe_lb.detach().item()
            status['Loss/total'] = loss.detach().item()
            if present is not None:
                status['Temporal/search_target_present'] = present.float().mean().item()
            if quality_loss is not None:
                status['Loss/temporal_quality'] = quality_loss.item()
                status['Temporal/history_reliability'] = pred_dict[
                    'temporal_reliability'].detach().mean().item()
                status['Temporal/quality_target_iou'] = pred_dict[
                    'temporal_quality_iou'].item()
                status['Temporal/unroll_steps'] = pred_dict['temporal_unroll_steps']
            if 'temporal_wrong_history_rate' in pred_dict:
                status['Temporal/wrong_history_rate'] = pred_dict[
                    'temporal_wrong_history_rate'].item()
            if generation_loss is not None:
                status["Loss/gmmt"] = generation_loss.item()
                if "gmmt_terminal_mse" in pred_dict:
                    status["Loss/gmmt_terminal_mse"] = pred_dict["gmmt_terminal_mse"].item()
                    status["Loss/gmmt_random_mse"] = pred_dict["gmmt_random_mse"].item()
                for name, value in pred_dict.items():
                    if name.startswith("gmmt_") and name not in (
                            "gmmt_loss", "gmmt_terminal_mse", "gmmt_random_mse"):
                        status["Loss/" + name] = value.item()
            if return_components:
                zero = track_loss.new_zeros(())
                return loss, status, {
                    'track': track_component,
                    'gmmt': generation_loss if generation_loss is not None else zero,
                    'quality': quality_loss if quality_loss is not None else zero,
                }
            return loss, status
        else:
            if return_components:
                raise ValueError('Loss components require return_status=True')
            return loss
