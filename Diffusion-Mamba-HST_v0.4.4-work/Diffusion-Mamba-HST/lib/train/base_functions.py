"""Factories for the single training split and the baseline optimizer."""
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from lib.train.data import PairDataset, ClipDataset, domain_sampling_weights
from lib.utils.runtime import worker_init


def build_train_dataset(manifest, cfg):
    cls = ClipDataset if cfg["data"].get("clip_len", 1) > 1 else PairDataset
    data = cls(manifest, cfg["train"]["train_split"], cfg["data"])
    weights, counts = None, None
    if cfg["train"].get("sampling", "uniform") == "domain_balanced":
        weights, counts = domain_sampling_weights(data)
    return data, weights, counts


def build_train_loader(data, weights, cfg, seed, device):
    data.set_epoch_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    sampler = (WeightedRandomSampler(weights, len(data), replacement=True,
                                     generator=torch.Generator().manual_seed(seed + 100000))
               if weights is not None else None)
    return DataLoader(data, batch_size=cfg["train"]["batch_size"],
                      shuffle=sampler is None, sampler=sampler,
                      num_workers=cfg["train"]["workers"], pin_memory=device.type == "cuda",
                      worker_init_fn=worker_init, generator=generator, drop_last=False)


def build_optimizer(model, cfg):
    params = [p for p in model.parameters() if p.requires_grad]
    if len({id(p) for p in params}) != len(params):
        raise ValueError("duplicate trainable parameter")
    optimizer = torch.optim.AdamW(params, lr=cfg["train"]["lr"],
                                  weight_decay=cfg["train"]["weight_decay"])
    return optimizer, params
