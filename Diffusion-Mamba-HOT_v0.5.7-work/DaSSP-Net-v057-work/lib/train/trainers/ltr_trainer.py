import datetime
from collections import OrderedDict
from lib.train.trainers import BaseTrainer
from lib.train.admin import AverageMeter, StatValue
from lib.train.admin import TensorboardWriter
import torch
import time
from torch.utils.data.distributed import DistributedSampler
from torch.cuda.amp import autocast
from torch.cuda.amp import GradScaler
from lib.utils.misc import get_world_size
import random
import os
from copy import deepcopy


class ModelEMA:
    """Device-aware EMA shadow of a tracking network.

    The shadow is kept out of the optimizer and follows the network after each
    successful optimizer step.  Non-floating buffers (for example counters)
    are copied exactly; floating tensors use the usual decay update.
    """
    def __init__(self, model, decay=0.999):
        self.ema = deepcopy(model).eval()
        self.decay = float(decay)
        for parameter in self.ema.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        source = model.state_dict()
        target = self.ema.state_dict()
        for name, value in target.items():
            src = source[name].detach()
            if value.is_floating_point():
                value.mul_(self.decay).add_(src.to(value.device), alpha=1.0 - self.decay)
            else:
                value.copy_(src.to(value.device))

    def state_dict(self):
        return self.ema.state_dict()

    def load_state_dict(self, state):
        self.ema.load_state_dict(state, strict=True)


class LTRTrainer(BaseTrainer):
    def __init__(self, actor, loaders, optimizer, settings, lr_scheduler=None, use_amp=False):
        """
        args:
            actor - The actor for training the network
            loaders - list of dataset loaders, e.g. [train_loader, val_loader]. In each epoch, the trainer runs one
                        epoch for each loader.
            optimizer - The optimizer used for training, e.g. Adam
            settings - Training settings
            lr_scheduler - Learning rate scheduler
        """
        super().__init__(actor, loaders, optimizer, settings, lr_scheduler)

        self._set_default_settings()

        # Initialize statistics variables
        self.stats = OrderedDict({loader.name: None for loader in self.loaders})

        # Initialize tensorboard
        if settings.local_rank in [-1, 0]:
            tensorboard_writer_dir = os.path.join(self.settings.env.tensorboard_dir, self.settings.project_path)
            if not os.path.exists(tensorboard_writer_dir):
                os.makedirs(tensorboard_writer_dir)
            self.tensorboard_writer = TensorboardWriter(tensorboard_writer_dir, [l.name for l in loaders])

            if settings.use_wandb:
                world_size = get_world_size()
                cur_train_samples = self.loaders[0].dataset.samples_per_epoch * max(0, self.epoch - 1)
                interval = (world_size * settings.batchsize)  # * interval

        self.move_data_to_gpu = getattr(settings, 'move_data_to_gpu', True)
        self.settings = settings
        self.use_amp = use_amp
        self.tmoe_verified = False
        cfg = getattr(actor, 'cfg', None)
        anti_overfit = getattr(getattr(cfg, 'MODEL', None), 'ANTI_OVERFIT', None)
        use_ema = bool(getattr(anti_overfit, 'USE_EMA', False))
        decay = float(getattr(anti_overfit, 'EMA_DECAY', 0.999))
        if use_ema:
            net = actor.net.module if hasattr(actor.net, 'module') else actor.net
            self.ema = ModelEMA(net, decay)
            print(f'EMA enabled: decay={decay:.6f}', flush=True)
        else:
            self.ema = None
        if use_amp:
            initial_scale = (1.0 if getattr(settings, 'fresh_training', False) else
                             1024.0 if getattr(settings, 'tmoe_enabled', False) else 65536.0)
            self.scaler = GradScaler(init_scale=initial_scale)

    def _set_default_settings(self):
        # Dict of all default values
        default = {'print_interval': 10,
                   'print_stats': None,
                   'description': ''}

        for param, default_value in default.items():
            if getattr(self.settings, param, None) is None:
                setattr(self.settings, param, default_value)

    def cycle_dataset(self, loader):
        """Do a cycle of training or validation."""

        self.actor.train(loader.training)
        torch.set_grad_enabled(loader.training)

        '''add fix rgb pretrained net bn, only used in box_head'''
        if self.settings.fix_bn:
            self.actor.fix_bns()

        self._init_timing()
        accumulation = (self.settings.grad_accum_steps if loader.training else 1)
        if loader.training:
            self.optimizer.zero_grad()

        for i, data in enumerate(loader, 1):
            self.data_read_done_time = time.time()
            # get inputs
            if self.move_data_to_gpu:
                data = data.to(self.device)

            self.data_to_gpu_time = time.time()

            data['epoch'] = self.epoch
            data['settings'] = self.settings
            # forward pass
            if not self.use_amp:
                loss, stats = self.actor(data)
            else:
                # The temporal actor first calls the same trainable TMoE
                # weights under no_grad, then again with gradients.  Cached
                # FP16 weight copies from the first call would detach the
                # experts in the supervised call.
                with autocast(cache_enabled=not getattr(self.settings, 'tmoe_enabled', False)):
                    loss, stats = self.actor(data)

            # backward pass and update weights
            if loader.training:
                if not torch.isfinite(loss).all():
                    raise FloatingPointError(
                        f"Non-finite loss at epoch={self.epoch}, batch={i}: {loss.detach().item()}"
                    )
                group_start = ((i - 1) // accumulation) * accumulation
                group_size = min(accumulation, len(loader) - group_start)
                update_now = i == group_start + group_size
                verify_tmoe = bool(getattr(self.settings, 'verify_tmoe_grad', False) and
                                   self.epoch == 1 and update_now and not self.tmoe_verified)
                if not self.use_amp:
                    (loss / group_size).backward()
                    if update_now:
                        if verify_tmoe:
                            before_tmoe = self._verify_tmoe_gradients()
                        if self.settings.grad_clip_norm > 0:
                            torch.nn.utils.clip_grad_norm_(
                                self.actor.net.parameters(), self.settings.grad_clip_norm)
                        self.optimizer.step()
                        if self.ema is not None:
                            net = self.actor.net.module if hasattr(self.actor.net, 'module') else self.actor.net
                            self.ema.update(net)
                        self.optimizer.zero_grad()
                else:
                    self.scaler.scale(loss / group_size).backward()
                    if update_now:
                        if verify_tmoe or self.settings.grad_clip_norm > 0:
                            self.scaler.unscale_(self.optimizer)
                        if verify_tmoe:
                            before_tmoe = self._verify_tmoe_gradients()
                        if self.settings.grad_clip_norm > 0:
                            torch.nn.utils.clip_grad_norm_(
                                self.actor.net.parameters(), self.settings.grad_clip_norm)
                        scale_before = self.scaler.get_scale()
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                        # A reduced scaler means the optimizer step was skipped
                        # because of overflow; the EMA must follow successful
                        # parameter updates only.
                        if self.ema is not None and self.scaler.get_scale() >= scale_before:
                            net = self.actor.net.module if hasattr(self.actor.net, 'module') else self.actor.net
                            self.ema.update(net)
                        self.optimizer.zero_grad()
                if verify_tmoe and update_now:
                    unchanged = [name for name, (param, previous) in before_tmoe.items()
                                 if torch.equal(param.detach(), previous)]
                    if unchanged and self.use_amp and self.scaler.get_scale() < scale_before:
                        print('AMP skipped an overflowing optimizer step; retrying TMoE update verification',
                              flush=True)
                    elif unchanged:
                        raise RuntimeError(f'TMoE expert did not update after optimizer step: {unchanged[0]}')
                    else:
                        self.tmoe_verified = True
                        print('Verified every selected TMoE expert and configured Transformer '
                              'parameter updated after optimizer step',
                              flush=True)

            # update statistics
            batch_size = data['template_images'].shape[loader.stack_dim]
            self._update_stats(stats, batch_size, loader)

            # print statistics
            self._print_stats(i, loader, batch_size)

        # calculate ETA after every epoch
        epoch_time = self.prev_time - self.start_time
        print("Epoch Time: " + str(datetime.timedelta(seconds=epoch_time)))
        print("Avg Data Time: %.5f" % (self.avg_date_time / self.num_frames * batch_size))
        print("Avg GPU Trans Time: %.5f" % (self.avg_gpu_trans_time / self.num_frames * batch_size))
        print("Avg Forward Time: %.5f" % (self.avg_forward_time / self.num_frames * batch_size))

    def _verify_tmoe_gradients(self):
        """Fail on an inactive routed layer before a long training run."""
        net = self.actor.net.module if hasattr(self.actor.net, 'module') else self.actor.net
        selected = getattr(net.backbone, 'tmoe_layer_indices', ())
        if not selected:
            raise RuntimeError('TMoE gradient verification requested without routed layers')
        snapshots = {}
        for index in selected:
            block = net.backbone.blocks[index]
            integrated = (block.trainable_transformer is not None and
                          hasattr(block.trainable_transformer, 'tmoe_projections'))
            if integrated:
                branches = tuple(block.trainable_transformer.tmoe_projections().items())
            elif block.serial_tmoe is not None:
                branches = (('serial', block.serial_tmoe),)
            else:
                branches = (('qkv', block.attn.tmoe_qkv), ('mlp', block.tmoe_mlp))
            for branch_name, module in branches:
                total = 0.0
                for expert_index, param in enumerate(module.experts):
                    name = f'blocks.{index}.{branch_name}.experts.{expert_index}'
                    if param.grad is None:
                        raise RuntimeError(f'TMoE expert gradient is missing: {name}')
                    if not torch.isfinite(param.grad).all():
                        raise RuntimeError(f'TMoE expert gradient is nonfinite: {name}')
                    total += float(param.grad.float().abs().sum())
                    snapshots[name] = (param, param.detach().clone())
                if total <= 0:
                    raise RuntimeError(f'TMoE expert gradients are all zero: blocks.{index}.{branch_name}')
                print(f'TMoE gradient blocks.{index}.{branch_name}: {total:.6g}', flush=True)
            if block.trainable_transformer is not None:
                transformer = block.trainable_transformer
                qkv_weight = (transformer.attn.qkv.q.linear.weight if integrated else
                              transformer.attn.qkv.weight)
                mlp_weight = (transformer.mlp.fc2.linear.weight if integrated else
                              transformer.mlp.fc2.weight)
                for part_name, param in (
                        ('attn.qkv.weight', qkv_weight),
                        ('mlp.fc2.weight', mlp_weight)):
                    name = f'blocks.{index}.trainable_transformer.{part_name}'
                    if param.grad is None or not torch.isfinite(param.grad).all() or \
                            not bool((param.grad != 0).any()):
                        raise RuntimeError(f'Trainable Transformer has no finite gradient: {name}')
                    snapshots[name] = (param, param.detach().clone())
                    print(f'Trainable Transformer gradient {name}: '
                          f'{float(param.grad.float().abs().sum()):.6g}', flush=True)
            if net.temporal_mode == 'layerwise_spectral_query':
                interaction = block.layerwise_interaction
                if interaction is None:
                    raise RuntimeError(f'Missing layerwise cross-attention at block {index}')
                for part_name, param in (
                        ('query_read', interaction.query_read.in_proj_weight),
                        ('search_read', interaction.search_read.in_proj_weight)):
                    name = f'blocks.{index}.layerwise_interaction.{part_name}'
                    if param.grad is None:
                        raise RuntimeError(f'Layerwise cross-attention gradient is missing: {name}')
                    if not torch.isfinite(param.grad).all():
                        raise RuntimeError(f'Layerwise cross-attention gradient is nonfinite: {name}')
                    if not bool((param.grad != 0).any()):
                        raise RuntimeError(f'Layerwise cross-attention gradient is zero: {name}')
                    snapshots[name] = (param, param.detach().clone())
                    print(f'Layerwise cross-attention gradient {name}: '
                          f'{float(param.grad.float().abs().sum()):.6g}', flush=True)
        if net.temporal_mode == 'layerwise_spectral_query':
            context = net.target_query
            checks = [('initial_projection', context.initializer.initial_projection.weight),
                      ('slot_embedding', context.initializer.slot_embedding),
                      ('stage_embedding', context.stage_embedding),
                      ('stage_state_weight', context.state_weight)]
            prefix = 'target_query.'
        elif net.temporal_mode == 'learned_query_serial_tmoe':
            context = net.target_query
            checks = [('track_query', context.track_query),
                      ('query_embed', context.query_embed)]
            prefix = 'target_query.'
        elif net.temporal_mode == 'first_template_query':
            context = net.target_query
            checks = [('initial_projection', context.initial_projection.weight),
                      ('slot_embedding', context.slot_embedding)]
            prefix = 'target_query.'
        else:
            context = net.temporal_context
            checks = [('initial_projection', context.initial_projection.weight),
                      ('update_projection', context.update_projection.weight),
                      ('recurrent', context.recurrent.weight_ih),
                      ('score_logit', context.score_logit.weight)]
            prefix = 'temporal_context.'
        for name, param in checks:
            if param.grad is None or not torch.isfinite(param.grad).all() or \
                    not bool((param.grad != 0).any()):
                raise RuntimeError(f'Target query/temporal module has no finite gradient: {name}')
            snapshots[prefix + name] = (param, param.detach().clone())
            print(f'{prefix} gradient {name}: '
                  f'{float(param.grad.float().abs().sum()):.6g}', flush=True)
        if (net.temporal_mode == 'multi_template' and net.gmmt is None and
                self.actor.cfg.MODEL.TEMPORAL.VIT_MEMORY):
            for index in selected:
                param = net.backbone.blocks[index].attn.temporal_memory_scale
                if param.grad is None or not torch.isfinite(param.grad).all() or \
                        not bool((param.grad != 0).any()):
                    raise RuntimeError(f'Prior-frame ViT memory has no finite gradient: block {index}')
                print(f'ViT memory gradient blocks.{index}: {float(param.grad.abs().sum()):.6g}',
                      flush=True)
        return snapshots

    def train_epoch(self):
        """Do one epoch for each loader."""
        for loader in self.loaders:
            if self.epoch % loader.epoch_interval == 0:
                # 2021.1.10 Set epoch
                if isinstance(loader.sampler, DistributedSampler):
                    loader.sampler.set_epoch(self.epoch)
                self.cycle_dataset(loader)

        self._stats_new_epoch()
        if self.settings.local_rank in [-1, 0]:
            self._write_tensorboard()

    def _init_timing(self):
        self.num_frames = 0
        self.start_time = time.time()
        self.prev_time = self.start_time
        self.avg_date_time = 0
        self.avg_gpu_trans_time = 0
        self.avg_forward_time = 0

    def _update_stats(self, new_stats: OrderedDict, batch_size, loader):
        # Initialize stats if not initialized yet
        if loader.name not in self.stats.keys() or self.stats[loader.name] is None:
            self.stats[loader.name] = OrderedDict({name: AverageMeter() for name in new_stats.keys()})

        # add lr state
        if loader.training:
            lr_list = self.lr_scheduler.get_last_lr()
            for i, lr in enumerate(lr_list):
                var_name = 'LearningRate/group{}'.format(i)
                if var_name not in self.stats[loader.name].keys():
                    self.stats[loader.name][var_name] = StatValue()
                self.stats[loader.name][var_name].update(lr)

        for name, val in new_stats.items():
            if name not in self.stats[loader.name].keys():
                self.stats[loader.name][name] = AverageMeter()
            self.stats[loader.name][name].update(val, batch_size)

    def _print_stats(self, i, loader, batch_size):
        self.num_frames += batch_size
        current_time = time.time()
        batch_fps = batch_size / (current_time - self.prev_time)
        average_fps = self.num_frames / (current_time - self.start_time)
        prev_frame_time_backup = self.prev_time
        self.prev_time = current_time

        self.avg_date_time += (self.data_read_done_time - prev_frame_time_backup)
        self.avg_gpu_trans_time += (self.data_to_gpu_time - self.data_read_done_time)
        self.avg_forward_time += current_time - self.data_to_gpu_time

        # if i % self.settings.print_interval == 0 or i == loader.__len__():
        if i % 10 == 0 or i == loader.__len__():
            print_str = '[%s: %d, %d / %d] ' % (loader.name, self.epoch, i, loader.__len__())
            print_str += 'FPS: %.1f (%.1f)  ,  ' % (average_fps, batch_fps)

            # 2021.12.14 add data time print
            print_str += 'DataTime: %.3f (%.3f)  ,  ' % (self.avg_date_time / self.num_frames * batch_size, self.avg_gpu_trans_time / self.num_frames * batch_size)
            print_str += 'ForwardTime: %.3f  ,  ' % (self.avg_forward_time / self.num_frames * batch_size)
            print_str += 'TotalTime: %.3f  ,  ' % ((current_time - self.start_time) / self.num_frames * batch_size)

            for name, val in self.stats[loader.name].items():
                if (self.settings.print_stats is None or name in self.settings.print_stats):
                    if hasattr(val, 'avg'):
                        print_str += '%s: %.5f  ,  ' % (name, val.avg)

            print(print_str[:-5])
            log_str = print_str[:-5] + '\n'
            with open(self.settings.log_file, 'a') as f:
                f.write(log_str)

    def _stats_new_epoch(self):
        # Record learning rate
        for loader in self.loaders:
            if loader.training:
                try:
                    lr_list = self.lr_scheduler.get_last_lr()
                except:
                    lr_list = self.lr_scheduler._get_lr(self.epoch)
                for i, lr in enumerate(lr_list):
                    var_name = 'LearningRate/group{}'.format(i)
                    if var_name not in self.stats[loader.name].keys():
                        self.stats[loader.name][var_name] = StatValue()
                    self.stats[loader.name][var_name].update(lr)

        for loader_stats in self.stats.values():
            if loader_stats is None:
                continue
            for stat_value in loader_stats.values():
                if hasattr(stat_value, 'new_epoch'):
                    stat_value.new_epoch()

    def _write_tensorboard(self):
        if self.epoch == 1:
            self.tensorboard_writer.write_info(self.settings.script_name, self.settings.description)

        self.tensorboard_writer.write_epoch(self.stats, self.epoch)
