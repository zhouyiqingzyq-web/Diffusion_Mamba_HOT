import os
import torch
from torch.utils.data.distributed import DistributedSampler
# datasets related
from lib.train.dataset import Lasot, Got10k, MSCOCOSeq, ImagenetVID, TrackingNet
from lib.train.dataset import Lasot_lmdb, Got10k_lmdb, MSCOCOSeq_lmdb, ImagenetVID_lmdb, TrackingNet_lmdb
from lib.train.dataset import VisEvent, LasHeR, DepthTrack
from lib.train.dataset import HSI3D, IMEC25Train
from lib.train.data import sampler, opencv_loader, processing, LTRLoader
import lib.train.data.transforms as tfm
from lib.utils.misc import is_main_process


def update_settings(settings, cfg):
    settings.print_interval = cfg.TRAIN.PRINT_INTERVAL
    settings.search_area_factor = {'template': cfg.DATA.TEMPLATE.FACTOR,
                                   'search': cfg.DATA.SEARCH.FACTOR}
    settings.output_sz = {'template': cfg.DATA.TEMPLATE.SIZE,
                          'search': cfg.DATA.SEARCH.SIZE}
    settings.center_jitter_factor = {'template': cfg.DATA.TEMPLATE.CENTER_JITTER,
                                     'search': cfg.DATA.SEARCH.CENTER_JITTER}
    settings.scale_jitter_factor = {'template': cfg.DATA.TEMPLATE.SCALE_JITTER,
                                    'search': cfg.DATA.SEARCH.SCALE_JITTER}
    settings.grad_clip_norm = cfg.TRAIN.GRAD_CLIP_NORM
    settings.print_stats = None
    settings.batchsize = cfg.TRAIN.BATCH_SIZE
    settings.scheduler_type = cfg.TRAIN.SCHEDULER.TYPE
    settings.fix_bn = getattr(cfg.TRAIN, "FIX_BN", False) # add for fixing base model bn layer
    settings.train_data_type = getattr(cfg.TRAIN.PROMPT, "DATATYPE", "")
    settings.temporal_training = cfg.MODEL.TEMPORAL.MODE != "none"
    settings.grad_accum_steps = int(getattr(cfg.TRAIN, 'GRAD_ACCUM_STEPS', 1))
    if settings.grad_accum_steps < 1:
        raise ValueError('TRAIN.GRAD_ACCUM_STEPS must be positive')
    settings.verify_tmoe_grad = getattr(cfg.TRAIN, "VERIFY_TMOE_GRAD", False)
    settings.tmoe_enabled = cfg.MODEL.TMOE.ENABLED
    settings.fresh_training = bool(getattr(cfg.MODEL, 'TRAIN_FROM_SCRATCH', False))


def names2datasets(name_list: list, settings, image_loader):
    assert isinstance(name_list, list)
    datasets = []
    for name in name_list:
        assert name in ["LASOT", "GOT10K_vottrain", "GOT10K_votval", "GOT10K_train_full", "GOT10K_official_val", "COCO17", "VID", "TRACKINGNET",
                        "DepthTrack_train", "DepthTrack_val", "LasHeR_all", "LasHeR_train", "LasHeR_val", "VisEvent",
                        "HSI_train", "HSI_val", "HSI_train_vis", "HSI_val_vis", 
                        "HSI_train_nir", "HSI_train_all", "HSI_val_nir", "HSI_train_rednir", "HSI_val_rednir",
                        "IMEC25_train"]
        if name == "DepthTrack_train":
            datasets.append(DepthTrack(settings.env.depthtrack_dir, dtype='rgbcolormap', split='train'))
        if name == "DepthTrack_val":
            datasets.append(DepthTrack(settings.env.depthtrack_dir, dtype='rgbcolormap', split='val'))
        if name == "LasHeR_all":
            datasets.append(LasHeR(settings.env.lasher_dir, dtype='rgbrgb', split='all'))
        if name == "LasHeR_train":
            datasets.append(LasHeR(settings.env.lasher_dir, dtype='rgbrgb', split='train'))
        if name == "LasHeR_val":
            datasets.append(LasHeR(settings.env.lasher_dir, dtype='rgbrgb', split='val'))
        if name == "VisEvent":
            datasets.append(VisEvent(settings.env.visevent_dir, dtype='rgbrgb', split='train'))
        """Following is rgb dataset"""
        if name == "LASOT":
            if settings.use_lmdb:
                print("Building lasot dataset from lmdb")
                datasets.append(Lasot_lmdb(settings.env.lasot_lmdb_dir, split='train', image_loader=image_loader))
            else:
                datasets.append(Lasot(settings.env.lasot_dir, split='train', image_loader=image_loader))
        if name == "GOT10K_vottrain":
            if settings.use_lmdb:
                print("Building got10k from lmdb")
                datasets.append(Got10k_lmdb(settings.env.got10k_lmdb_dir, split='vottrain', image_loader=image_loader))
            else:
                datasets.append(Got10k(settings.env.got10k_dir, split='vottrain', image_loader=image_loader))
        if name == "GOT10K_train_full":
            if settings.use_lmdb:
                print("Building got10k_train_full from lmdb")
                datasets.append(Got10k_lmdb(settings.env.got10k_lmdb_dir, split='train_full', image_loader=image_loader))
            else:
                datasets.append(Got10k(settings.env.got10k_dir, split='train_full', image_loader=image_loader))
        if name == "GOT10K_votval":
            if settings.use_lmdb:
                print("Building got10k from lmdb")
                datasets.append(Got10k_lmdb(settings.env.got10k_lmdb_dir, split='votval', image_loader=image_loader))
            else:
                datasets.append(Got10k(settings.env.got10k_dir, split='votval', image_loader=image_loader))
        if name == "GOT10K_official_val":
            if settings.use_lmdb:
                raise ValueError("Not implement")
            else:
                datasets.append(Got10k(settings.env.got10k_val_dir, split=None, image_loader=image_loader))
        if name == "COCO17":
            if settings.use_lmdb:
                print("Building COCO2017 from lmdb")
                datasets.append(MSCOCOSeq_lmdb(settings.env.coco_lmdb_dir, version="2017", image_loader=image_loader))
            else:
                datasets.append(MSCOCOSeq(settings.env.coco_dir, version="2017", image_loader=image_loader))
        if name == "VID":
            if settings.use_lmdb:
                print("Building VID from lmdb")
                datasets.append(ImagenetVID_lmdb(settings.env.imagenet_lmdb_dir, image_loader=image_loader))
            else:
                datasets.append(ImagenetVID(settings.env.imagenet_dir, image_loader=image_loader))
        if name == "TRACKINGNET":
            if settings.use_lmdb:
                print("Building TrackingNet from lmdb")
                datasets.append(TrackingNet_lmdb(settings.env.trackingnet_lmdb_dir, image_loader=image_loader))
            else:
                # raise ValueError("NOW WE CAN ONLY USE TRACKINGNET FROM LMDB")
                datasets.append(TrackingNet(settings.env.trackingnet_dir, image_loader=image_loader))
        if name == "HSI_train_vis":
            datasets.append(HSI3D(os.path.join(settings.env.hsi_dir, 'HSI-VIS'), split='VIS', image_loader=image_loader))
        if name == "HSI_train_nir":
            datasets.append(HSI3D(os.path.join(settings.env.hsi_dir, 'HSI-NIR'), split='NIR', image_loader=image_loader))
        if name == "HSI_train_rednir":
            datasets.append(HSI3D(os.path.join(settings.env.hsi_dir, 'HSI-RedNIR'), split='RedNIR', image_loader=image_loader))
        if name == "HSI_train_all":
            datasets.append(HSI3D(os.path.join(settings.env.hsi_dir, 'HSI-VIS'), split='VIS', image_loader=image_loader))
            datasets.append(HSI3D(os.path.join(settings.env.hsi_dir, 'HSI-NIR'), split='NIR', image_loader=image_loader))
            datasets.append(HSI3D(os.path.join(settings.env.hsi_dir, 'HSI-RedNIR'), split='RedNIR', image_loader=image_loader))
        if name == "IMEC25_train":
            datasets.append(IMEC25Train(settings.env.imec25_train_dir, image_loader=image_loader))
    return datasets

def build_dataloaders(cfg, settings):
    # Data transform
    # Note: for multimodal data, ToGrayscale and Normalize need modify
    transform_joint = tfm.Transform(tfm.ToGrayscale(probability=0.05),
                                    tfm.RandomHorizontalFlip(probability=0.5))

    transform_train = tfm.Transform(tfm.ToTensorAndJitter(0.2),
                                    tfm.RandomHorizontalFlip_Norm(probability=0.5),
                                    tfm.Normalize(mean=cfg.DATA.MEAN, std=cfg.DATA.STD))

    transform_val = tfm.Transform(tfm.ToTensor(),
                                  tfm.Normalize(mean=cfg.DATA.MEAN, std=cfg.DATA.STD))

    # The tracking pairs processing module
    output_sz = settings.output_sz
    search_area_factor = settings.search_area_factor

    prediction_closed_loop = getattr(cfg.DATA, 'SAMPLER_MODE', '') in (
        'causal_predicted', 'ordered_multi_template_predicted')
    independent_search_crops = (getattr(cfg.TRAIN, 'CLIP_SUPERVISION', 'last') ==
                                'unordered_state_all' or
                                getattr(cfg.TRAIN, 'CLIP_SUPERVISION', 'last') in
                                ('ordered_multi_template_all', 'first_template_query_all',
                                 'learned_query_serial_tmoe_all', 'layerwise_spectral_query_all'))
    data_processing_train = processing.ViPTProcessing(search_area_factor=search_area_factor,
                                                       output_sz=output_sz,
                                                       center_jitter_factor=settings.center_jitter_factor,
                                                       scale_jitter_factor=settings.scale_jitter_factor,
                                                       mode='sequence',
                                                       transform=transform_train,
                                                       joint_transform=(None if prediction_closed_loop else transform_joint),
                                                       settings=settings,
                                                       prediction_closed_loop=prediction_closed_loop,
                                                       independent_search_crops=independent_search_crops)

    data_processing_val = processing.ViPTProcessing(search_area_factor=search_area_factor,
                                                     output_sz=output_sz,
                                                     center_jitter_factor=settings.center_jitter_factor,
                                                     scale_jitter_factor=settings.scale_jitter_factor,
                                                     mode='sequence',
                                                     transform=transform_val,
                                                     joint_transform=(None if prediction_closed_loop else transform_joint),
                                                     settings=settings,
                                                     prediction_closed_loop=prediction_closed_loop,
                                                     independent_search_crops=independent_search_crops)

    # Train sampler and loader
    settings.num_template = getattr(cfg.DATA.TEMPLATE, "NUMBER", 1)
    settings.num_search = getattr(cfg.DATA.SEARCH, "NUMBER", 1)
    sampler_mode = getattr(cfg.DATA, "SAMPLER_MODE", "causal")
    if getattr(cfg.DATA, 'FALSE_COLOR_ORDER', 'RGB') not in ('BGR', 'RGB'):
        raise ValueError('DATA.FALSE_COLOR_ORDER must be BGR or RGB')
    if sampler_mode in ('ordered_multi_template', 'ordered_multi_template_predicted',
                        'odtrack_ordered') and \
            cfg.DATA.FALSE_COLOR_ORDER != 'RGB':
        raise ValueError('Ordered multi-template training requires the RGB false-color protocol')
    train_cls = getattr(cfg.TRAIN, "TRAIN_CLS", False)

    train_datasets = names2datasets(cfg.DATA.TRAIN.DATASETS_NAME, settings, opencv_loader)
    for dataset in train_datasets:
        if isinstance(dataset, HSI3D):
            dataset.rgb_order = getattr(cfg.DATA, 'FALSE_COLOR_ORDER', 'RGB') == 'RGB'
    dataset_train = sampler.TrackingSampler(datasets=train_datasets,
                                            p_datasets=cfg.DATA.TRAIN.DATASETS_RATIO,
                                            samples_per_epoch=cfg.DATA.TRAIN.SAMPLE_PER_EPOCH,
                                            max_gap=cfg.DATA.MAX_SAMPLE_INTERVAL, num_search_frames=settings.num_search,
                                            num_template_frames=settings.num_template, processing=data_processing_train,
                                            frame_sample_mode=sampler_mode, train_cls=train_cls,
                                            internal_batch_size=cfg.DATA.TRAIN.INTERNAL_BATCH_SIZE,
                                            initial_gap=getattr(cfg.DATA, 'INITIAL_SAMPLE_INTERVAL', 5),
                                            max_step_gap=getattr(cfg.DATA, 'MAX_STEP_INTERVAL', 8),
                                            early_clip_prob=getattr(cfg.DATA, 'EARLY_CLIP_PROB', 0.3))

    train_sampler = DistributedSampler(dataset_train) if settings.local_rank != -1 else None
    shuffle = False if settings.local_rank != -1 else True

    # HSI_train_all samples one domain per TrackingSampler item.  Batching
    # those items with the generic collate function would mix 16/25/15-band
    # tensors and fail before the model sees a batch.  Preserve the requested
    # effective B while drawing the B samples inside one homogeneous sampler
    # item (the same-domain protocol used by the original HOT loader).
    loader_batch_size = cfg.TRAIN.BATCH_SIZE
    internal_batch_size = cfg.DATA.TRAIN.INTERNAL_BATCH_SIZE
    if ('HSI_train_all' in cfg.DATA.TRAIN.DATASETS_NAME and
            int(cfg.TRAIN.BATCH_SIZE) > 1):
        loader_batch_size = 1
        internal_batch_size = int(cfg.TRAIN.BATCH_SIZE)
        print(f'HSI same-domain batching: loader_batch_size=1, '
              f'internal_batch_size={internal_batch_size} '
              f'(effective B={cfg.TRAIN.BATCH_SIZE})', flush=True)
    dataset_train.internal_batch_size = internal_batch_size

    loader_train = LTRLoader('train', dataset_train, training=True, batch_size=loader_batch_size,
                             shuffle=shuffle, num_workers=cfg.TRAIN.NUM_WORKER, drop_last=True,
                             stack_dim=1, sampler=train_sampler)
    

    # Validation samplers and loaders(visevent no val split)
    if cfg.DATA.VAL.DATASETS_NAME[0] is None:
        loader_val = None
    else:
        val_datasets = names2datasets(cfg.DATA.VAL.DATASETS_NAME, settings, opencv_loader)
        for dataset in val_datasets:
            if isinstance(dataset, HSI3D):
                dataset.rgb_order = getattr(cfg.DATA, 'FALSE_COLOR_ORDER', 'RGB') == 'RGB'
        dataset_val = sampler.TrackingSampler(datasets=val_datasets,
                                            p_datasets=cfg.DATA.VAL.DATASETS_RATIO,
                                            samples_per_epoch=cfg.DATA.VAL.SAMPLE_PER_EPOCH,
                                            max_gap=cfg.DATA.MAX_SAMPLE_INTERVAL, num_search_frames=settings.num_search,
                                            num_template_frames=settings.num_template, processing=data_processing_val,
                                            frame_sample_mode=sampler_mode, train_cls=train_cls,
                                            internal_batch_size=cfg.DATA.TRAIN.INTERNAL_BATCH_SIZE,
                                            early_clip_prob=getattr(cfg.DATA, 'EARLY_CLIP_PROB', 0.3))
        val_sampler = DistributedSampler(dataset_val) if settings.local_rank != -1 else None
        loader_val = LTRLoader('val', dataset_val, training=False, batch_size=cfg.TRAIN.BATCH_SIZE,
                            num_workers=cfg.TRAIN.NUM_WORKER, drop_last=True, stack_dim=1, sampler=val_sampler,
                            epoch_interval=cfg.TRAIN.VAL_EPOCH_INTERVAL)

    return loader_train, loader_val


def get_optimizer_scheduler(net, cfg):
    if getattr(cfg.MODEL, 'TRAIN_FROM_SCRATCH', False):
        named = [(name.removeprefix('module.'), parameter)
                 for name, parameter in net.named_parameters()]
        prompt_prefixes = ('backbone.patch_embed_prompt_hsi.',
                           'backbone.prompt_hsi_blocks_new.',
                           'backbone.prompt_hsi_norms_new.')
        serial_unused_prefixes = (
            'semantic_anchor.prior_attention.',
            'semantic_anchor.structured_attention.',
            'semantic_anchor.prototype_norm.',
            'semantic_anchor.query_norm.',
            'semantic_anchor.online_prototype_norm.',
            'semantic_anchor.local_projection.')
        serial_unused_exact = {
            'semantic_anchor.prior_scale',
            'semantic_anchor.structured_scale',
            'semantic_anchor.source_roles',
            'semantic_anchor.local_scale'}
        def serial_unused(name):
            return (cfg.MODEL.SEMANTIC.SERIAL_FUSION and
                    (name.startswith(serial_unused_prefixes) or
                     name in serial_unused_exact))
        unexpected = [name for name, parameter in named
                      if (name.startswith('backbone.') and parameter.requires_grad and
                          not name.startswith(prompt_prefixes) and '.tmoe_' not in name and
                          not name.endswith('.temporal_memory_scale') and
                          '.serial_tmoe.' not in name and
                          '.trainable_transformer.' not in name and
                          '.layerwise_interaction.' not in name) or
                      (not name.startswith('backbone.') and not parameter.requires_grad
                       and not serial_unused(name))]
        if unexpected:
            raise ValueError(f'Invalid prompt/TMoE/Transformer freeze policy: {unexpected[:8]}')
        trainable = [(name, parameter) for name, parameter in named if parameter.requires_grad]
        prompts = [parameter for name, parameter in trainable
                   if name.startswith(prompt_prefixes)]
        experts = [parameter for name, parameter in trainable
                   if '.tmoe_' in name or '.serial_tmoe.' in name or
                   '.trainable_transformer.' in name or
                   '.layerwise_interaction.' in name or
                   name.endswith('.temporal_memory_scale')]
        denoiser = [parameter for name, parameter in trainable
                    if name.startswith('gmmt.denoiser.')]
        other = [parameter for name, parameter in trainable
                 if not name.startswith('backbone.') and
                 not name.startswith('gmmt.denoiser.')]
        if not all((prompts, experts, other)) or (cfg.MODEL.GMMT.ENABLED and not denoiser):
            raise ValueError('Fresh optimizer is missing an HSI prompt, expert or head group')
        groups = [
            {'params': prompts, 'lr': cfg.TRAIN.LR * cfg.TRAIN.BACKBONE_MULTIPLIER},
            {'params': experts, 'lr': cfg.TRAIN.TMOE_LR},
            {'params': other, 'lr': cfg.TRAIN.LR},
        ]
        if denoiser:
            groups.append({'params': denoiser, 'lr': cfg.TRAIN.GMMT_DENOISER_LR})
        optimizer = torch.optim.AdamW(groups, weight_decay=cfg.TRAIN.WEIGHT_DECAY)
        warmup = int(getattr(cfg.TRAIN, 'SCRATCH_WARMUP_EPOCHS', 5))
        scheduler_type = cfg.TRAIN.SCHEDULER.TYPE
        if scheduler_type == 'scratch_cosine' and 0 < warmup < cfg.TRAIN.EPOCH:
            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer,
                [torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.2,
                                                   total_iters=warmup),
                 torch.optim.lr_scheduler.CosineAnnealingLR(
                     optimizer, T_max=cfg.TRAIN.EPOCH - warmup, eta_min=1e-6)],
                milestones=[warmup])
        elif scheduler_type == 'resume_cosine' and getattr(cfg.TRAIN, 'RESUME_FILE', ''):
            # The checkpoint restores the current group LRs. BaseTrainer restores
            # last_epoch, so CosineAnnealingLR decays those LRs smoothly to epoch 40.
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=cfg.TRAIN.EPOCH, eta_min=1e-6)
        else:
            raise ValueError('Fresh training needs scratch_cosine with warmup, or resume_cosine with RESUME_FILE')
        print(f'Fresh-run trainable parameters: {sum(parameter.numel() for _, parameter in trainable):,}; '
              f'frozen backbone parameters: {sum(parameter.numel() for name, parameter in named if name.startswith("backbone.") and not parameter.requires_grad):,}')
        return optimizer, scheduler
    if cfg.MODEL.GMMT.ENABLED:
        trainable = [(name, param) for name, param in net.named_parameters() if param.requires_grad]
        unexpected = [name for name, _ in trainable
                      if not (name.removeprefix("module.").startswith(
                          ("gmmt.", "gmmt_head.", "temporal_context.")) or
                          (cfg.MODEL.TMOE.ENABLED and '.tmoe_' in name and
                           name.removeprefix("module.").startswith("backbone.blocks.")))]
        if unexpected or not trainable:
            raise ValueError(f"Invalid GMMT trainable parameter set: {unexpected[:8]}")
        if cfg.MODEL.TMOE.ENABLED:
            tmoe = [param for name, param in trainable if '.tmoe_' in name]
            denoiser = [param for name, param in trainable
                        if name.removeprefix('module.').startswith('gmmt.denoiser.')]
            other = [param for name, param in trainable
                     if '.tmoe_' not in name and
                     not name.removeprefix('module.').startswith('gmmt.denoiser.')]
            if not tmoe or not other:
                raise ValueError('Spectral TMoE and temporal/head parameters must both train')
            groups = [{'params': tmoe, 'lr': cfg.TRAIN.TMOE_LR},
                      {'params': other, 'lr': cfg.TRAIN.LR}]
            if denoiser:
                groups.append({'params': denoiser,
                               'lr': cfg.TRAIN.GMMT_DENOISER_LR})
        else:
            groups = [param for _, param in trainable]
        optimizer = torch.optim.AdamW(groups, lr=cfg.TRAIN.LR,
                                      weight_decay=cfg.TRAIN.WEIGHT_DECAY)
        if cfg.TRAIN.SCHEDULER.TYPE != 'step':
            raise ValueError("GMMT currently requires step scheduler")
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, cfg.TRAIN.LR_DROP_EPOCH)
        print(f"GMMT trainable parameters: {sum(p.numel() for _, p in trainable):,}")
        return optimizer, scheduler
    train_type = getattr(cfg.TRAIN.PROMPT, "TYPE", "")
    train_data_type = getattr(cfg.TRAIN.PROMPT, "DATATYPE", "")
    train_data_type = 'hsi'
    print(f"train_data_type: {train_data_type}")

    if 'vipt' in train_type:
        print("Only training prompt parameters. They are: ")
        extension_enabled = any((bool(getattr(cfg.MODEL.MAMBA, 'ENABLE', False)),
                                 bool(getattr(cfg.MODEL.DIFFUSION, 'ENABLE', False)),
                                 bool(getattr(cfg.MODEL.HIVIT_PRIOR, 'ENABLE', False)),
                                 bool(getattr(cfg.MODEL.PREV_SEARCH_MEM, 'ENABLE', False)),
                                 bool(getattr(cfg.MODEL.HYBRID_ADAPTER, 'ENABLE', False)),
                                 bool(getattr(cfg.MODEL.TEMPORAL_INTERACT, 'ENABLE', False))))
        freeze_orig = bool(getattr(cfg.MODEL.BACKBONE_FREEZE, 'FREEZE_ORIG_ADAPTERS', False)) and extension_enabled
        extension_params = []
        for n, p in net.named_parameters():
            if "prompt" in n and train_data_type in n and not freeze_orig:
                p.requires_grad = True
                print(n)
            elif extension_enabled and n.removeprefix('module.').startswith(
                    ('backbone.cs_mamba.', 'dm_hot.diffusion.', 'dm_hot.hivit_prior.',
                     'dm_hot.prev_search.', 'dm_hot.hybrid.',
                     'dm_hot.temporal_interact.')):
                clean_name = n.removeprefix('module.')
                # BandGroupedHiViTAdapter marks only its grouped body frozen;
                # Prompt/Adapter/Interaction parameters are intentionally
                # trainable PEFT layers even when HIVIT_PRIOR.FREEZE=True.
                hivit_frozen = (clean_name.startswith('dm_hot.hivit_prior.') and
                                getattr(cfg.MODEL.HIVIT_PRIOR, 'FREEZE', True) and
                                not p.requires_grad)
                p.requires_grad = not hivit_frozen
                if not hivit_frozen:
                    extension_params.append(p)
            else:
                p.requires_grad = False
        if freeze_orig:
            leaked = [n for n, p in net.named_parameters()
                      if ('backbone.patch_embed_prompt_hsi.' in n or
                          'backbone.prompt_hsi_blocks_new.' in n or
                          'backbone.prompt_hsi_norms_new.' in n) and p.requires_grad]
            if leaked:
                raise RuntimeError(f'Frozen original ViPT adapter leak: {leaked[:6]}')
        total = sum(p.numel() for p in net.parameters())
        active = sum(p.numel() for p in net.parameters() if p.requires_grad)
        print(f'Optimizer freeze audit: trainable={active:,}/{total:,} '
              f'({100.0 * active / max(total, 1):.3f}%), '
              f'original_adapters_frozen={freeze_orig}', flush=True)
        # ``group_prompt`` is an intentional HiViT PEFT parameter and its
        # name also contains "prompt".  It already belongs to the extension
        # group; exclude it here so AdamW never receives the same tensor twice.
        extension_ids = {id(p) for p in extension_params}
        prompt_params = [p for n, p in net.named_parameters()
                         if 'prompt' in n and p.requires_grad and id(p) not in extension_ids]
        param_dicts = ([{'params': prompt_params}] if prompt_params else [])
        if extension_params:
            param_dicts.append({"params": extension_params})
                
    else:
        param_dicts = [
            {"params": [p for n, p in net.named_parameters() if "backbone" not in n and p.requires_grad]},
            {
                "params": [p for n, p in net.named_parameters() if "backbone" in n and p.requires_grad],
                "lr": cfg.TRAIN.LR * cfg.TRAIN.BACKBONE_MULTIPLIER,
            },
        ]
        if is_main_process():
            print("Learnable parameters are shown below.")
            for n, p in net.named_parameters():
                if p.requires_grad:
                    print(n)

    # for n, p in net.named_parameters():
    #     if p.requires_grad:
    #         print ('trained n = ', n)
    n_parameters = sum(p.numel() for n, p in net.named_parameters() if p.requires_grad)
    print(f'Number of trainable params: {n_parameters / (1e6)}M')

    if cfg.TRAIN.OPTIMIZER == "ADAMW":
        optimizer = torch.optim.AdamW(param_dicts, lr=cfg.TRAIN.LR,
                                      weight_decay=cfg.TRAIN.WEIGHT_DECAY)
    else:
        raise ValueError("Unsupported Optimizer")
    if cfg.TRAIN.SCHEDULER.TYPE == 'step':
        lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, cfg.TRAIN.LR_DROP_EPOCH)
    elif cfg.TRAIN.SCHEDULER.TYPE == "Mstep":
        lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer,
                                                            milestones=cfg.TRAIN.SCHEDULER.MILESTONES,
                                                            gamma=cfg.TRAIN.SCHEDULER.GAMMA)
    else:
        # lr_scheduler = None
        raise ValueError("Unsupported scheduler")
    return optimizer, lr_scheduler
