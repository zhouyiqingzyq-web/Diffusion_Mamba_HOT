"""Conditioned decoder layers and topology-aware traversal (independent implementation)."""
import torch
from torch import nn

def spatial_order(h,w,axis,device):
    ids=torch.arange(h*w,device=device).reshape(h,w)
    if axis=="column": ids=ids.T.contiguous()
    if axis in ("row","column"):
        ids=ids.clone();ids[1::2]=ids[1::2].flip(1)
    elif axis!="raster":raise ValueError("invalid scan axis")
    return ids.flatten()

class LocalGatedFFN(nn.Module):
    """Experimental time-conditioned spatial FFN; input is already time-modulated.
    Hidden width approximately matches the two-linear baseline parameter budget.
    No score-based target-selection or confidence gate is involved.
    """
    def __init__(self,dim,ff_mult):
        super().__init__()
        hidden=max(1,round(2*ff_mult*dim/3))
        self.project=nn.Linear(dim,2*hidden)
        self.spatial=nn.Conv2d(2*hidden,2*hidden,3,padding=1,groups=2*hidden)
        self.out=nn.Linear(hidden,dim)

    def forward(self,x,hw):
        if hw is None:raise ValueError("local gated FFN requires dense spatial tokens")
        h,w=hw
        v=self.project(x)
        v=self.spatial(v.transpose(1,2).reshape(len(v),-1,h,w)).flatten(2).transpose(1,2)
        a,b=v.chunk(2,-1)
        return self.out(torch.nn.functional.gelu(a)*b)


class ConditionalLayer(nn.Module):
    """Condition at every layer, with separate time-adaptive modulation and local features."""
    def __init__(self,c,mixer):
        super().__init__();d=c["dim"]
        self.mix=mixer;self.norm=nn.LayerNorm(d);self.ff_norm=nn.LayerNorm(d)
        self.cond=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,2*d))
        self.time=nn.Sequential(nn.SiLU(),nn.Linear(d,4*d))
        self.gated_ff=c.get("decoder_ffn","standard")=="local_gated"
        self.ff=(LocalGatedFFN(d,c["ff_mult"]) if self.gated_ff else
                 nn.Sequential(nn.Linear(d,c["ff_mult"]*d),nn.GELU(),nn.Linear(c["ff_mult"]*d,d)))
        self.local=nn.Conv2d(d,d,3,padding=1,groups=d) if c.get("decoder_local") else None
    def forward(self,x,t,mask,visual,hw=None,axis="raster",visual_affine=None):
        a,b=(self.cond(visual) if visual_affine is None else visual_affine).chunk(2,-1)
        ta,tb,tc,td=self.time(t).chunk(4,-1)
        u=self.norm(x)*(1+a+ta[:,None])+b+tb[:,None]
        if self.local is not None and hw is not None:
            h,w=hw
            u=u+self.local(u.transpose(1,2).reshape(len(u),-1,h,w)).flatten(2).transpose(1,2)
        if self.mix is not None:
            if hw is not None:
                order=spatial_order(*hw,axis,x.device)
                u=self.mix(u[:,order],None)[:,order.argsort()]
            else:u=self.mix(u,mask)
            x=x+u
        v=self.ff_norm(x)*(1+tc[:,None])+td[:,None]
        x=x+(self.ff(v,hw) if self.gated_ff else self.ff(v))
        return x if mask is None else x*mask[...,None]
