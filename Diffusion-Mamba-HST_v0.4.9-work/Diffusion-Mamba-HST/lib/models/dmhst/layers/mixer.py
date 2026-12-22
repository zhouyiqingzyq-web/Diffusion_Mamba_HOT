"""Interchangeable Transformer and Mamba sequence mixers."""
import torch
from torch import nn
import torch.nn.functional as F

class ReferenceSelectiveSSM(nn.Module):
    """Readable Mamba-v1-style selective recurrence, not official fused kernel.
    This backend has separate parameterization; never mix its results with native backend."""
    def __init__(self,d,state=8,expand=2,conv=3):
        super().__init__(); inner=d*expand; self.inner=inner; self.state=state; self.conv=conv
        self.in_proj=nn.Linear(d,2*inner,bias=False)
        self.dw=nn.Conv1d(inner,inner,conv,groups=inner,padding=conv-1)
        self.parameters_proj=nn.Linear(inner,inner+2*state,bias=False)
        self.A_log=nn.Parameter(torch.arange(1,state+1).float().log()[None].repeat(inner,1))
        self.D=nn.Parameter(torch.ones(inner))
        self.out=nn.Linear(inner,d,bias=False)
    def forward(self,x):
        u,z=self.in_proj(x).chunk(2,-1)
        u=F.silu(self.dw(u.transpose(1,2))[...,:x.shape[1]].transpose(1,2))
        dt,b,c=self.parameters_proj(u).split([self.inner,self.state,self.state],-1)
        dt=F.softplus(dt-2)
        # fp32 recurrence for numerical stability, including under autocast.
        A=-self.A_log.float().exp()
        h=torch.zeros((x.shape[0],self.inner,self.state),device=x.device,dtype=torch.float32)
        ys=[]
        for i in range(x.shape[1]):
            delta=dt[:,i].float()
            h=torch.exp(delta[...,None]*A[None])*h+delta[...,None]*b[:,i,None,:].float()*u[:,i,:,None].float()
            ys.append((h*c[:,i,None,:].float()).sum(-1)+self.D.float()*u[:,i].float())
        y=torch.stack(ys,1).to(u.dtype)*F.silu(z)
        return self.out(y)

class Mixer(nn.Module):
    def __init__(self,c):
        super().__init__(); d=c["dim"]; self.kind=c["mixer"]; self.bidirectional=c["bidirectional"]
        if self.kind=="transformer": self.f=nn.MultiheadAttention(d,c["heads"],batch_first=True)
        elif self.kind=="mamba":
            def make():
                if c["ssm_backend"]=="reference": return ReferenceSelectiveSSM(d,c["d_state"],c["expand"],c["d_conv"])
                if c["ssm_backend"]=="native":
                    try: from mamba_ssm import Mamba
                    except ImportError as e: raise RuntimeError("Install mamba-ssm/causal-conv1d or explicitly select reference") from e
                    return Mamba(d_model=d,d_state=c["d_state"],d_conv=c["d_conv"],expand=c["expand"])
                raise ValueError("unknown ssm_backend")
            self.f=make()
            if self.bidirectional: self.b=make()
        else: raise ValueError("unknown mixer")
    def run(self,x):
        if self.kind=="transformer": return self.f(x,x,x,need_weights=False)[0]
        y=self.f(x)
        if self.bidirectional: y=(y+self.b(x.flip(1)).flip(1))*.5
        return y
    def forward(self,x,mask=None):
        # Exclude padding from recurrence rather than allowing zero tokens to alter state.
        if mask is None or bool(mask.all()): return self.run(x)
        out=torch.zeros_like(x)
        for i in range(len(x)):
            keep=mask[i]
            if keep.any(): out[i,keep]=self.run(x[i:i+1,keep])[0]
        return out

