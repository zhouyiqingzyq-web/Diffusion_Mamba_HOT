"""Factories for the single training split and the baseline optimizer."""
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from lib.train.data import PairDataset, ClipDataset, domain_sampling_weights
from lib.utils.runtime import worker_init


def build_train_dataset(manifest, cfg):
    if cfg["model"].get("backbone_kind")=="kpf4_dssab":
        from lib.train.data.kpf4_dataset import KPF4ClipDataset
        cls=KPF4ClipDataset
    else:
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
    if cfg["model"].get("backbone_kind") == "kpf4_dssab":
        from lib.train.data.kpf4_sampler import DomainBatchSampler
        if weights is not None:
            raise ValueError("KPF4 requires unique full coverage, not weighted replacement")
        batches = DomainBatchSampler(data, cfg["train"]["batch_size"], seed)
        return DataLoader(data, batch_sampler=batches,
                          num_workers=cfg["train"]["workers"], pin_memory=device.type == "cuda",
                          worker_init_fn=worker_init, generator=generator)
    return DataLoader(data, batch_size=cfg["train"]["batch_size"],
                      shuffle=sampler is None, sampler=sampler,
                      num_workers=cfg["train"]["workers"], pin_memory=device.type == "cuda",
                      worker_init_fn=worker_init, generator=generator, drop_last=False)


def build_optimizer(model, cfg):
    params = [p for p in model.parameters() if p.requires_grad]
    if len({id(p) for p in params}) != len(params):
        raise ValueError("duplicate trainable parameter")
    if cfg["model"].get("backbone_kind")=="kpf4_dssab":
        if cfg["model"].get("vit_source") == "dassp_vipt":
            prior = model.conditioner.vit.vipt
            vit_ids = {id(p) for module in (prior.patch_embed_prompt_hsi,
                prior.prompt_hsi_blocks_new, prior.prompt_hsi_norms_new)
                for p in module.parameters() if p.requires_grad}
            group_name = "vipt_hsi"
            group_lr = cfg["train"]["lr"]
        else:
            vit_ids={id(p) for p in model.conditioner.vit.blocks[-4:].parameters() if p.requires_grad}
            group_name = "vit_last4"
            group_lr = cfg["train"]["vit_lr"]
        groups=[{"params":[p for p in params if id(p) not in vit_ids],"lr":cfg["train"]["lr"],"name":"new"},
                {"params":[p for p in params if id(p) in vit_ids],"lr":group_lr,"name":group_name}]
        if any(not group["params"] for group in groups):
            raise ValueError("KPF4 optimizer has an empty parameter group")
        optimizer=torch.optim.AdamW(groups,weight_decay=cfg["train"]["weight_decay"])
    else:
        optimizer = torch.optim.AdamW(params, lr=cfg["train"]["lr"],
                                      weight_decay=cfg["train"]["weight_decay"])
    return optimizer, params
