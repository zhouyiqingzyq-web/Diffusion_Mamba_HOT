"""Functional streaming Mamba-style visual recurrence.
The temporal state is external, differentiable, and identical in training and evaluation.
Not the official Mamba fused kernel; native spatial Mamba is a separate backend.
"""
from typing import NamedTuple
import math
import torch
from torch import nn
import torch.nn.functional as F

class Cache(NamedTuple):
    conv: torch.Tensor   # B,K,I,W-1, causal input-convolution history
    ssm: torch.Tensor    # B,K,I,N, fp32 selective recurrent state
    tokens: torch.Tensor # B,K,D, readout for current-frame visual conditioning

class SelectiveStep(nn.Module):
    def __init__(self,d,inner,state,width):
        super().__init__()
        self.inner=inner;self.state=state;self.width=width
        self.in_proj=nn.Linear(d,2*inner,bias=False)
        self.conv_weight=nn.Parameter(torch.empty(inner,width))
        self.conv_bias=nn.Parameter(torch.zeros(inner))
        nn.init.kaiming_uniform_(self.conv_weight,a=math.sqrt(5))
        rank=max(1,math.ceil(d/16))
        self.x_proj=nn.Linear(inner,rank+2*state,bias=False)
        self.dt_proj=nn.Linear(rank,inner)
        nn.init.constant_(self.dt_proj.bias,-2.)
        self.A_log=nn.Parameter(torch.arange(1,state+1).float().log()[None].repeat(inner,1))
        self.D=nn.Parameter(torch.ones(inner))
        self.out=nn.Linear(inner,d,bias=False)
    def empty(self,x):
        return (x.new_zeros((*x.shape[:-1],self.inner,self.width-1)),
                torch.zeros(*x.shape[:-1],self.inner,self.state,device=x.device,dtype=torch.float32))
    def forward(self,x,conv=None,h=None,valid=None):
        if conv is None:
            conv,h=self.empty(x)
        if h is None or conv.shape!=(*x.shape[:-1],self.inner,self.width-1) or h.shape!=(*x.shape[:-1],self.inner,self.state):
            raise ValueError("temporal cache shape mismatch")
        if valid is not None:
            conv=conv.masked_fill(~valid[:,None,None,None],0)
            h=h.masked_fill(~valid[:,None,None,None],0)
        u,z=self.in_proj(x).chunk(2,-1)
        window=torch.cat([conv.to(u),u[...,None]],-1)
        v=F.silu((window*self.conv_weight.to(u)).sum(-1)+self.conv_bias.to(u))
        dt,b,c=self.x_proj(v).split([self.dt_proj.in_features,self.state,self.state],-1)
        dt=F.softplus(self.dt_proj(dt).float()).clamp_min(1e-6)
        # Explicit selective input-dependent delta, B and C. Stable negative A.
        A=-self.A_log.float().exp()
        h=torch.exp(dt[...,None]*A)*h.float()+dt[...,None]*b[...,None,:].float()*v[...,None].float()
        y=(h*c[...,None,:].float()).sum(-1)+self.D.float()*v.float()
        out=self.out(y.to(z)*F.silu(z))
        return out,window[...,1:],h

class StreamingVisualSSM(nn.Module):
    """K parallel temporal streams, one recurrent update per stream per observed frame."""
    def __init__(self,c):
        super().__init__();d=c["dim"];k=c["visual_tokens"];self.k=k
        self.query=nn.Parameter(torch.randn(1,k,d)*.02)
        self.pool=nn.MultiheadAttention(d,c["heads"],batch_first=True)
        self.read=nn.MultiheadAttention(d,c["heads"],batch_first=True)
        self.norm=nn.LayerNorm(d);self.qnorm=nn.LayerNorm(d)
        self.cell=SelectiveStep(d,d*c.get("temporal_expand",1),c.get("temporal_d_state",8),c.get("temporal_d_conv",3))
        self.out_norm=nn.LayerNorm(d)
        self.group_aware=c.get("temporal_group",False)
        self.current_read=c.get("temporal_current_read",False)
        if self.group_aware:
            self.anchor_norm=nn.LayerNorm(d)
            self.group_norm=nn.LayerNorm(d)
        if self.current_read:
            self.read_current=nn.MultiheadAttention(d,c["heads"],batch_first=True)
            self.current_norm=nn.LayerNorm(d)

    def forward(self,x,state=None,valid=None,group_maps=None,template_groups=None):
        b,n,d=x.shape
        q=self.query.expand(b,-1,-1)
        if state is None:
            tokens=x.new_zeros(b,self.k,d)
            conv,h=self.cell.empty(tokens)
            valid=torch.zeros(b,dtype=torch.bool,device=x.device)
        else:
            conv,h,tokens=state
            if tokens.shape!=(b,self.k,d) or valid is None or valid.shape!=(b,):
                raise ValueError("invalid streaming temporal state")
        tokens=tokens.masked_fill(~valid[:,None,None],0)
        # Prior frame only; structural validity, never confidence or GT box gating.
        x=self.norm(x+self.read(x,tokens,tokens,need_weights=False)[0]*valid[:,None,None].to(x))
        if self.group_aware:
            if group_maps is None or template_groups is None or group_maps.shape!=(b,self.k,n,d) or template_groups.shape!=(b,self.k,d):
                raise ValueError("group-aware SSM requires one aligned group map and template descriptor per slot")
            # Each slot observes its own spectral group plus the globally matched feature.
            q=self.anchor_norm(q+template_groups)
            local=self.group_norm(group_maps+x[:,None]).reshape(b*self.k,n,d)
            query=q.reshape(b*self.k,1,d)
            pooled=self.pool(query,local,local,need_weights=False)[0].reshape(b,self.k,d)
            obs=self.qnorm(q+pooled)
        else:
            obs=self.qnorm(q+self.pool(q,x,x,need_weights=False)[0])
        y,conv,h=self.cell(obs,conv,h,valid)
        tokens=self.out_norm(obs+y)
        if self.current_read:
            # Current observation is causal, independent of boxes and diffusion noise.
            # This gives the recurrence a localization gradient even on the last clip frame.
            x=self.current_norm(x+self.read_current(x,tokens,tokens,need_weights=False)[0])
        return x,Cache(conv,h,tokens)
