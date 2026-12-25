import os
# loss function related
from lib.utils.box_ops import giou_loss
from torch.nn.functional import l1_loss
from torch.nn import BCEWithLogitsLoss
# train pipeline related
from lib.train.trainers import LTRTrainer
# distributed training related
from torch.nn.parallel import DistributedDataParallel as DDP
# some more advanced functions
from .base_functions import *
# network related
from lib.models.vipt import build_ostrack
from lib.models.vipt import build_viptrack
# forward propagation related
from lib.train.actors import ViPTActor
# for import modules
import importlib

from ..utils.focal_loss import FocalLoss


def run(settings):
    settings.description = 'Training script for vipt'

    # update the default configs with config file
    if not os.path.exists(settings.cfg_file):
        raise ValueError("%s doesn't exist." % settings.cfg_file)
    config_module = importlib.import_module("lib.config.%s.config" % settings.script_name)
    cfg = config_module.cfg
    config_module.update_config_from_file(settings.cfg_file)
    if settings.local_rank in [-1, 0]:
        print("New configuration is shown below.")
        for key in cfg.keys():
            print("%s configuration:" % key, cfg[key])
            print('\n')

    # update settings based on cfg
    update_settings(settings, cfg)

    # Record the training log
    log_dir = os.path.join(settings.save_dir, 'logs')
    if settings.local_rank in [-1, 0]:
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)
    settings.log_file = os.path.join(log_dir, "%s-%s.log" % (settings.script_name, settings.config_name))

    # Build dataloaders
    # loader_train_vis, loader_train_nir, loader_train_rednir, loader_val = build_dataloaders(cfg, settings)
    loader_train, loader_val = build_dataloaders(cfg, settings)

    # Create network
    if settings.script_name == "vipt":
        net = build_viptrack(cfg)
    else:
        raise ValueError("illegal script name")

    # wrap networks to distributed one
    net.cuda()
    if settings.local_rank != -1:
        # net = torch.nn.SyncBatchNorm.convert_sync_batchnorm(net)  # add syncBN converter
        net = DDP(net, device_ids=[settings.local_rank], find_unused_parameters=True)
        settings.device = torch.device("cuda:%d" % settings.local_rank)
    else:
        settings.device = torch.device("cuda:0")
    settings.deep_sup = getattr(cfg.TRAIN, "DEEP_SUPERVISION", False)
    settings.distill = getattr(cfg.TRAIN, "DISTILL", False)
    settings.distill_loss_type = getattr(cfg.TRAIN, "DISTILL_LOSS_TYPE", "KL")
    # Loss functions and Actors
    if settings.script_name == "vipt":
        # here cls loss and cls weight are not use
        focal_loss = FocalLoss()
        objective = {'giou': giou_loss, 'l1': l1_loss, 'focal': focal_loss, 'cls': BCEWithLogitsLoss()}
        loss_weight = {'giou': cfg.TRAIN.GIOU_WEIGHT, 'l1': cfg.TRAIN.L1_WEIGHT, 'focal': 1., 'cls': 1.0}
        actor = ViPTActor(net=net, objective=objective, loss_weight=loss_weight, settings=settings, cfg=cfg)
    else:
        raise ValueError("illegal script name")

    # Optimizer, parameters, and learning rates
    optimizer, lr_scheduler = get_optimizer_scheduler(net, cfg)
    use_amp = getattr(cfg.TRAIN, "AMP", False)
    settings.save_epoch_interval = getattr(cfg.TRAIN, "SAVE_EPOCH_INTERVAL", 1)
    settings.save_last_n_epoch = getattr(cfg.TRAIN, "SAVE_LAST_N_EPOCH", 1)

    if loader_val is None:
        trainer = LTRTrainer(actor, [loader_train], optimizer, settings, lr_scheduler, use_amp=use_amp)
    else:
        trainer = LTRTrainer(actor, [loader_train, loader_val], optimizer, settings, lr_scheduler, use_amp=use_amp)
    
    # train process
    resume_file = getattr(cfg.TRAIN, 'RESUME_FILE', '')
    if resume_file:
        trainer.load_checkpoint(resume_file)
        if not 0 < trainer.epoch < cfg.TRAIN.EPOCH:
            raise ValueError(f'Resume epoch {trainer.epoch} must be below target epoch {cfg.TRAIN.EPOCH}')
        print(f'Resumed complete training state at epoch {trainer.epoch} from {resume_file}', flush=True)
        resume_lr_scale = float(getattr(cfg.TRAIN, 'RESUME_LR_SCALE', 0.0))
        if resume_lr_scale:
            if not 0 < resume_lr_scale <= 1 or cfg.TRAIN.SCHEDULER.TYPE != 'resume_cosine':
                raise ValueError('TRAIN.RESUME_LR_SCALE requires (0, 1] and resume_cosine')
            expected_lrs = [cfg.TRAIN.LR * cfg.TRAIN.BACKBONE_MULTIPLIER,
                            cfg.TRAIN.TMOE_LR, cfg.TRAIN.LR]
            if len(trainer.optimizer.param_groups) != len(expected_lrs):
                raise ValueError('Resume LR restart requires the three fresh-run optimizer groups')
            restarted_lrs = [base_lr * resume_lr_scale for base_lr in expected_lrs]
            for group, lr in zip(trainer.optimizer.param_groups, restarted_lrs):
                group['lr'] = lr
                group['initial_lr'] = lr
            trainer.lr_scheduler.base_lrs = restarted_lrs
            trainer.lr_scheduler._last_lr = restarted_lrs
            print(f'Restarted resumed optimizer LRs at {restarted_lrs}; '
                  f'continuing cosine schedule through epoch {cfg.TRAIN.EPOCH}', flush=True)
    trainer.train(cfg.TRAIN.EPOCH,
                  load_latest=not bool(resume_file) and not cfg.MODEL.TRAIN_FROM_SCRATCH,
                  fail_safe=cfg.MODEL.TEMPORAL.MODE not in (
                      'spatiotemporal', 'first_template_query', 'learned_query_serial_tmoe',
                      'layerwise_spectral_query'))
