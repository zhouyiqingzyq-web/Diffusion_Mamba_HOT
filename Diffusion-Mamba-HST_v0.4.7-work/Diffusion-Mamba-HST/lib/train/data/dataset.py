"""Chronological training pairs and clips."""
import numpy as np
import torch
from torch.utils.data import Dataset
from lib.data import load_manifest
from .augmentation import augment_clip
from .processing import HSITrackingProcessing
from .causal import pair_indices, clip_indices, select_clip

class PairDataset(Dataset):
    def __init__(self,manifest,split,cfg):
        self.seqs=load_manifest(manifest,split); self.cfg=cfg
        self.pairs=pair_indices(self.seqs)
        self.processing=HSITrackingProcessing(cfg)
        self.epoch_seed=0
        if not self.pairs: raise ValueError("no valid training pairs")
    def __len__(self): return len(self.pairs)
    def set_epoch_seed(self, seed):
        self.epoch_seed=int(seed)
    def sample_rng(self,index):
        if self.cfg.get("search_crop_mode","past_gt")=="gt_jitter":
            return np.random.RandomState((self.epoch_seed*1000003+index*9176+271828)%(2**32))
        return np.random
    def __getitem__(self,index):
        si,j=self.pairs[index]; s=self.seqs[si]; c=self.cfg
        past=np.flatnonzero(s["valid"][:j]); rng=self.sample_rng(index)
        # Template precedes search; no search GT in conditions.
        zidx=int(past[0]) if rng.rand()<.7 else int(rng.choice(past))
        return augment_clip([self.make_frame(si,j,zidx,rng)],c,rng)[0]
    def make_frame(self,si,j,zidx,rng=None,prepared_template=None):
        return self.processing.make_frame(self.seqs[si],j,zidx,rng,prepared_template)

class ClipDataset(PairDataset):
    """Chronological, possibly nonconsecutive search frames; one fixed past template."""
    def __init__(self,manifest,split,cfg):
        super().__init__(manifest,split,cfg)
        self.n=cfg["clip_len"];self.span=cfg["clip_span"]
        self.pairs=clip_indices(self.seqs,self.pairs,self.n,self.span)
        if not self.pairs: raise ValueError("no eligible training clips; adjust clip length/span")
    def indices(self,index,rng=None):
        return select_clip(self.seqs,self.pairs,index,self.cfg,rng)
    def __getitem__(self,index):
        rng=self.sample_rng(index)
        si,zidx,selected=self.indices(index,rng)
        prepared=(self.processing.prepare_template(self.seqs[si],zidx)
                  if self.cfg.get("search_crop_mode","past_gt")=="gt_jitter" else None)
        frames=augment_clip([self.make_frame(si,j,zidx,rng,prepared) for j in selected],self.cfg,rng)
        return {k:torch.stack([v[k] for v in frames]) for k in frames[0]}


