"""Chronological training pairs and clips."""
import numpy as np
import torch
from torch.utils.data import Dataset
from lib.data import load_manifest, decode, crop_spec, crop, to_crop, history_tensor
from .augmentation import augment_clip

class PairDataset(Dataset):
    def __init__(self,manifest,split,cfg):
        self.seqs=load_manifest(manifest,split); self.cfg=cfg
        self.pairs=[(i,j) for i,s in enumerate(self.seqs) for j in range(1,len(s["paths"])) if s["valid"][j] and s["valid"][:j].any()]
        if not self.pairs: raise ValueError("no valid training pairs")
    def __len__(self): return len(self.pairs)
    def __getitem__(self,index):
        si,j=self.pairs[index]; s=self.seqs[si]; c=self.cfg
        past=np.flatnonzero(s["valid"][:j]); rng=np.random
        # Template precedes search; no search GT in conditions.
        zidx=int(past[0]) if rng.rand()<.7 else int(rng.choice(past))
        return augment_clip([self.make_frame(si,j,zidx)],c)[0]
    def make_frame(self,si,j,zidx):
        s=self.seqs[si]; c=self.cfg; rng=np.random
        past=np.flatnonzero(s["valid"][:j])
        pidx=int(past[-1]); prev=s["boxes"][pidx].copy()
        prev[:2]+=rng.normal(0,c["center_jitter"],2)*prev[2:]
        prev[2:]*=np.exp(rng.normal(0,c["scale_jitter"],2))
        spec=crop_spec(prev,c["search_factor"]); target=to_crop(s["boxes"][j],spec)
        # Out-of-crop targets are explicit negatives, never silently recentered.
        visible=bool((target[:2]>=0).all() and (target[:2]<1).all() and (target[2:]<=1).all())
        z,zm,zw=decode(s,zidx,c["max_bands"]); x,xm,xw=decode(s,j,c["max_bands"])
        hist=s["boxes"][past[-c["history"]:]].copy()
        hist[:,:2]+=rng.normal(0,c["center_jitter"],hist[:,:2].shape)*hist[:,2:]
        hist[:,2:]*=np.exp(rng.normal(0,c["scale_jitter"],hist[:,2:].shape))
        h,hm=history_tensor(hist,spec,c["history"])
        return dict(z=crop(z,crop_spec(s["boxes"][zidx],c["template_factor"]),c["template_size"]),
                    x=crop(x,spec,c["search_size"]),zm=zm,xm=xm,zw=zw,xw=xw,
                    hist=h,hm=hm,target=torch.from_numpy(target.clip(0,1)),visible=torch.tensor(visible))

class ClipDataset(PairDataset):
    """Chronological, possibly nonconsecutive search frames; one fixed past template."""
    def __init__(self,manifest,split,cfg):
        super().__init__(manifest,split,cfg)
        self.n=cfg["clip_len"];self.span=cfg["clip_span"]
        self.pairs=[(i,j) for i,j in self.pairs
                    if self.seqs[i]["valid"][max(int(np.flatnonzero(self.seqs[i]["valid"])[0])+1,j-self.span+1):j].sum()>=self.n-1]
        if not self.pairs: raise ValueError("no eligible training clips; adjust clip length/span")
    def indices(self,index):
        si,j=self.pairs[index];s=self.seqs[si]
        first_valid=int(np.flatnonzero(s["valid"])[0]);lo=max(first_valid+1,j-self.span+1)
        prev=np.flatnonzero(s["valid"][lo:j])+lo
        consecutive=np.arange(j-self.n+1,j)
        if self.cfg.get("contiguous_prob",0) and np.isin(consecutive,prev).all() and np.random.rand()<self.cfg["contiguous_prob"]:
            selected=consecutive.tolist()+[j]
        else:selected=sorted(np.random.choice(prev,self.n-1,replace=False).tolist()+[j])
        past=np.flatnonzero(s["valid"][:selected[0]])
        zidx=int(past[0]) if np.random.rand()<.7 else int(np.random.choice(past))
        return si,zidx,selected
    def __getitem__(self,index):
        si,zidx,selected=self.indices(index)
        frames=augment_clip([self.make_frame(si,j,zidx) for j in selected],self.cfg)
        return {k:torch.stack([v[k] for v in frames]) for k in frames[0]}


