"""One immutable anchor per item; the recipe selects padded or fixed clips."""
import numpy as np
import torch
from torch.utils.data import Dataset

from lib.data import load_manifest
from .kpf4_sampler import anchors, sample_indices, stable_seed
from .kpf4_processing import KPF4Processing, transform_clip


class KPF4ClipDataset(Dataset):
    def __init__(self, manifest, split, cfg):
        if split != "train":
            raise ValueError("KPF4ClipDataset is training-only")
        self.seqs = load_manifest(manifest, split)
        self.pairs = anchors(self.seqs, cfg)
        self.cfg = cfg
        self.processing = KPF4Processing(cfg)
        self.epoch_seed = 0

    def __len__(self):
        return len(self.pairs)

    def set_epoch_seed(self, seed):
        self.epoch_seed = int(seed)

    def __getitem__(self, index):
        si, anchor = self.pairs[index]
        sequence = self.seqs[si]
        rng = np.random.RandomState(stable_seed(self.epoch_seed, 0, index, "indices"))
        zidx, selected = sample_indices(sequence, anchor, self.cfg, rng)
        template = self.processing.template(sequence, zidx)
        frames = [self.processing.search(sequence, j,
                  np.random.RandomState(stable_seed(self.epoch_seed, 0, index, f"crop:{j}")))
                  for j in selected]
        z, zfc, zm, zw, frames = transform_clip(template, frames, self.cfg,
            np.random.RandomState(stable_seed(self.epoch_seed, 0, index, "transform")))
        n = self.cfg["clip_len"]
        out = {key: torch.stack([f[key] for f in frames] +
               [torch.zeros_like(frames[0][key]) for _ in range(n - len(frames))])
               for key in frames[0]}
        out.update(z=z, zfc=zfc, zm=zm, zw=zw,
                   temporal_valid=torch.tensor([True] * len(frames) + [False] * (n - len(frames))),
                   sample_id=torch.tensor(index, dtype=torch.int64),
                   template_index=torch.tensor(zidx, dtype=torch.int64))
        return out
