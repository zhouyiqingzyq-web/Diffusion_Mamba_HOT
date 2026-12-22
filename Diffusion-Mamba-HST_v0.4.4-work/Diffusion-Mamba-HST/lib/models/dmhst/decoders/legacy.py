"""Original time-conditioned decoder block."""
import torch
from torch import nn
import torch.nn.functional as F
from ..layers.mixer import Mixer

class DenoiseBlock(nn.Module):
    def __init__(self,c):
        super().__init__(); d=c["dim"]
        self.mix=Mixer(c) if c.get("spatial_mixer",True) else None; self.ln=nn.LayerNorm(d); self.ln2=nn.LayerNorm(d)
        self.mod=nn.Sequential(nn.SiLU(),nn.Linear(d,4*d))
        self.ff=nn.Sequential(nn.Linear(d,d*c["ff_mult"]),nn.GELU(),nn.Linear(d*c["ff_mult"],d))
    def forward(self,x,t,mask):
        a,b,c,d=self.mod(t).chunk(4,-1)
        if self.mix is not None: x=x+self.mix(self.ln(x)*(1+a[:,None])+b[:,None],mask)
        x=x+self.ff(self.ln2(x)*(1+c[:,None])+d[:,None])
        return x if mask is None else x*mask[...,None]

