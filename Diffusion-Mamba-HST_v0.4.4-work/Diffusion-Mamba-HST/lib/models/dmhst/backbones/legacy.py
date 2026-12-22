"""Original native-band backbone retained as controlled reference."""
import torch
from torch import nn
import torch.nn.functional as F
from lib.utils.box_ops import grid_xy
from ..layers.mixer import Mixer

class NativeBandEncoder(nn.Module):
    """Shared per-band patch projection and wavelength-aware masked pooling."""
    def __init__(self,d,patch,cfg):
        super().__init__()
        self.patch=nn.Conv2d(1,d,patch,stride=patch)
        self.wave=nn.Sequential(nn.Linear(2,d),nn.SiLU(),nn.Linear(d,d))
        self.score=nn.Linear(d,1)
        self.pos=nn.Linear(2,d)
        self.norm=nn.LayerNorm(d)
        self.band_mixer=Mixer(dict(cfg,mixer="mamba",bidirectional=True)) if cfg.get("spectral_ssm",False) else None
    def forward(self,x,mask,wave):
        b,c,h,w=x.shape
        p=self.patch(x.reshape(b*c,1,h,w)); ph,pw=p.shape[-2:]
        p=p.flatten(2).transpose(1,2).reshape(b,c,ph*pw,-1)
        p=p+self.wave(wave)[:,:,None]
        if self.band_mixer is not None:
            # Sort by physical wavelength (or explicit relative index if unknown).
            # State propagation uses valid bands only, not padded channels.
            order=wave[...,0].argsort(dim=1,stable=True)
            tokens=p.mean(2)
            idx=order[...,None].expand_as(tokens)
            seq=tokens.gather(1,idx)
            valid=mask.gather(1,order)
            v=self.band_mixer(seq,valid)
            recovered=torch.zeros_like(v).scatter(1,idx,v)
            p=p+recovered[:,:,None]
        logits=self.score(p).squeeze(-1).masked_fill(~mask[:,:,None],-torch.inf)
        p=(logits.softmax(dim=1)[...,None]*p).sum(1)
        return self.norm(p+self.pos(grid_xy(ph,pw,x.device))),ph,pw

class Conditioner(nn.Module):
    def __init__(self,c):
        super().__init__(); d=c["dim"]; self.use_history=c["use_history"]
        self.encoder=NativeBandEncoder(d,c["patch"],c)
        self.cross=nn.MultiheadAttention(d,c["heads"],batch_first=True)
        self.norm=nn.LayerNorm(d)
        self.hist=nn.Sequential(nn.Linear(4,d),nn.SiLU(),nn.Linear(d,d))
        self.temporal=Mixer(dict(c,mixer="mamba",bidirectional=False)) if c.get("temporal_ssm",False) else None
    def forward(self,b):
        z,_,_=self.encoder(b["z"],b["zm"],b["zw"])
        x,h,w=self.encoder(b["x"],b["xm"],b["xw"])
        x=self.norm(x+self.cross(x,z,z,need_weights=False)[0])
        if self.use_history or self.temporal is not None:
            hs=self.hist(b["hist"])
            hm=b["hm"][...,None].to(hs)
            if self.temporal is None:
                x=x+(hs*hm).sum(1,keepdim=True)/hm.sum(1,keepdim=True).clamp_min(1)
            else:
                temporal_state=self.temporal(hs,b["hm"])
                # history_tensor right-aligns the observed sequence.
                x=x+temporal_state[:,-1:] * b["hm"].any(1)[:,None,None]
        return x,h,w

