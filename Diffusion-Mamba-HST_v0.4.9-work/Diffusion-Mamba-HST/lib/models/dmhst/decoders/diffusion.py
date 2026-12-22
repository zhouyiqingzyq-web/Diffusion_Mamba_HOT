"""Cosine VP schedule; clean-state prediction; deterministic DDIM."""
import math
import torch
from torch import nn

class Diffusion(nn.Module):
    def __init__(self,steps=1000):
        super().__init__()
        if steps<2: raise ValueError("steps >= 2")
        t=torch.linspace(0,1,steps+1,dtype=torch.float64)
        a=torch.cos((t+.008)/1.008*math.pi/2).square(); a=a/a[0]
        betas=(1-a[1:]/a[:-1]).clamp(1e-5,.999)
        self.register_buffer("alpha_bar",torch.cumprod(1-betas,0).float())
        self.steps=steps
    def coeff(self,t,x):
        return self.alpha_bar[t].reshape(-1,*([1]*(x.ndim-1))).to(x)
    def noise(self,x,t,eps=None):
        eps=torch.randn_like(x) if eps is None else eps
        a=self.coeff(t,x)
        return a.sqrt()*x+(1-a).sqrt()*eps
    def times(self,n):
        if not 1<=n<=self.steps: raise ValueError("invalid NFE")
        return torch.linspace(self.steps-1,0,n).round().long().tolist()
    def sample(self,shape,device,denoise,n,generator=None,initial=None):
        x=torch.randn(shape,device=device,generator=generator) if initial is None else initial.clone()
        ts=self.times(n)
        for i,k in enumerate(ts):
            t=torch.full((shape[0],),k,device=device,dtype=torch.long)
            x0=denoise(x,t)
            if i==len(ts)-1: return x0
            a=self.alpha_bar[k].to(x); an=self.alpha_bar[ts[i+1]].to(x)
            eps=(x-a.sqrt()*x0)/(1-a).sqrt().clamp_min(1e-6)
            x=an.sqrt()*x0+(1-an).sqrt()*eps
        raise RuntimeError("unreachable")
