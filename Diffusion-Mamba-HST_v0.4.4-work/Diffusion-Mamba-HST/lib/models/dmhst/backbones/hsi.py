"""Independent target-conditioned native-band encoder and causal visual tokens.
No original tracker implementation or weights are bundled."""
import torch
from torch import nn
import torch.nn.functional as F
import math

def grid(h,w,device,dtype):
    a,b=torch.meshgrid((torch.arange(h,device=device,dtype=dtype)+.5)/h,
                       (torch.arange(w,device=device,dtype=dtype)+.5)/w,indexing="ij")
    return torch.stack((b,a),-1).reshape(1,h*w,2)

def masked_softmax(logits,mask,dim):
    # All caller samples have at least one valid physical band.
    return logits.masked_fill(~mask,torch.finfo(logits.dtype).min).softmax(dim)*mask

class BandStem(nn.Module):
    """Shared native-band multi-scale patch projection; no fixed band count."""
    def __init__(self,d,patch,multi=True):
        super().__init__(); self.patch=nn.Conv2d(1,d,patch,stride=patch)
        self.fine=nn.Conv2d(1,max(d//4,1),patch//2,stride=patch//2) if multi and patch>=2 and patch%2==0 else None
        self.mix=nn.Conv2d(max(d//4,1),d,1) if self.fine is not None else None
        self.wave=nn.Sequential(nn.Linear(2,d),nn.SiLU(),nn.Linear(d,d))
        self.norm=nn.LayerNorm(d)
    def forward(self,x,mask,wave):
        if not bool(mask.any(1).all()): raise ValueError("empty physical band mask")
        b,c,h,w=x.shape
        # Remove invalid channels before any projection (also protect from sentinel NaN).
        x=x.masked_fill(~mask[:,:,None,None],0).reshape(b*c,1,h,w)
        p=self.patch(x); h,w=p.shape[-2:]
        if self.fine is not None:
            p=p+self.mix(F.avg_pool2d(F.gelu(self.fine(x)),2))
        p=p.flatten(2).transpose(1,2).reshape(b,c,h*w,-1)
        safe_wave=wave.masked_fill(~mask[...,None],0)
        p=self.norm(p+self.wave(safe_wave)[:,:,None])
        return p.masked_fill(~mask[:,:,None,None],0),h,w

class SparseGroupExperts(nn.Module):
    """Small shared experts; dispatch only chosen group/sample pairs (not full backbones)."""
    def __init__(self,d,n,k):
        super().__init__(); self.n=n;self.k=k
        if not 1<=k<=n: raise ValueError("expert top-k must be in [1,n]")
        self.router=nn.Linear(d,n)
        self.experts=nn.ModuleList([nn.Sequential(nn.LayerNorm(d),nn.Linear(d,max(d//2,1)),nn.GELU(),nn.Linear(max(d//2,1),d)) for _ in range(n)])
    def forward(self,z,x,desc):
        b,g,d=desc.shape; p=self.router(desc).float().softmax(-1)
        vals,ids=p.topk(self.k,dim=-1)
        # Preserve gradient to router even in top1 mode.
        weights=vals/(vals.sum(-1,keepdim=True).detach().clamp_min(1e-6))
        zf=z.flatten(0,1); xf=x.flatten(0,1); dz=torch.zeros_like(zf);dx=torch.zeros_like(xf)
        flat=ids.flatten(0,1); weight=weights.flatten(0,1); counts=[]
        for i,expert in enumerate(self.experts):
            hits=(flat==i).nonzero(as_tuple=False)
            counts.append(hits.shape[0])
            if hits.numel():
                row,slot=hits.unbind(1); w=weight[row,slot,None,None].to(z)
                dz=dz.index_add(0,row,expert(zf[row])*w)
                dx=dx.index_add(0,row,expert(xf[row])*w.to(x))
        usage=F.one_hot(ids,self.n).float().mean(dim=(0,1,2))
        balance=self.n*(p.mean((0,1))*usage.detach()).sum()
        return z+dz.reshape_as(z),x+dx.reshape_as(x),balance,counts

class PairSpectralGroups(nn.Module):
    """Joint soft grouping from aligned per-band template/search descriptors."""
    def __init__(self,d,g,experts=0,topk=1,entropy_weight=0.):
        super().__init__();self.g=g;self.entropy_weight=entropy_weight
        self.desc=nn.Sequential(nn.Linear(3*d+4,d),nn.LayerNorm(d),nn.GELU(),nn.Linear(d,g+1))
        self.group_gate=nn.Sequential(nn.Linear(2*d,d),nn.GELU(),nn.Linear(d,1))
        self.group_norm=nn.LayerNorm(d)
        self.exp=SparseGroupExperts(d,experts,topk) if experts else None
    def forward(self,z,x,zm,xm,zw,xw,hz,wz,return_groups=False):
        # Template crop is centered on its initialized target, not a current GT or box proposal.
        pos=grid(hz,wz,z.device,z.dtype)
        center=torch.exp(-((pos-.5).square().sum(-1))/.10);center=center/center.sum(-1,keepdim=True)
        tz=(z*center[:,None,:,None]).sum(2);sx=x.mean(2)
        wave=torch.where(zm[...,None],zw,xw)
        wave=wave.masked_fill(~(zm|xm)[...,None],0)
        desc=torch.cat([tz,sx,(tz-sx).abs(),wave,zm[...,None].to(z),xm[...,None].to(z)],-1)
        logits=self.desc(desc); assign=logits[...,:self.g].softmax(-1)
        def aggregate(p,m):
            a=assign*m[...,None]
            # normalize each group over valid bands; soft assignment retains all bands.
            a=a/a.sum(1,keepdim=True).clamp_min(1e-6)
            gp=torch.einsum("bcg,bcnd->bgnd",a,p)
            w=masked_softmax(logits[...,-1],m,1)
            native=(p*w[:,:,None,None]).sum(1)
            return gp,native
        zg,zn=aggregate(z,zm);xg,xn=aggregate(x,xm)
        pair=torch.cat([zg.mean(2),xg.mean(2)],-1)
        group_weight=self.group_gate(pair).squeeze(-1).softmax(-1)
        balance=z.new_zeros(()); counts=[]
        if self.exp is not None:
            zg,xg,balance,counts=self.exp(zg,xg,(zg.mean(2)+xg.mean(2))*.5)
        # Full-band residual explicitly retained.
        zp=(zg*group_weight[:,:,None,None]).sum(1)
        xp=(xg*group_weight[:,:,None,None]).sum(1)
        # Discourage empty groups without assuming wavelength bins or hard partition.
        band=assign*(zm|xm)[...,None]
        mass=band.sum(1)/((zm|xm).sum(1,keepdim=True).clamp_min(1))
        group_balance=((mass-1/self.g).square()).mean()
        entropy=-(assign.float()*assign.float().clamp_min(1e-8).log()).sum(-1)
        entropy=(entropy*(zm|xm)).sum(1)/(zm|xm).sum(1).clamp_min(1)
        entropy=entropy/max(math.log(self.g),1e-6)
        result=(zn,xn,self.group_norm(zp),self.group_norm(xp),balance+group_balance+self.entropy_weight*entropy.mean(),
                {"expert_dispatch":counts,"group_mass":mass.detach(),"group_entropy":entropy.detach(),"group_weights":group_weight.detach()})
        return result+(zg,xg,group_weight,center) if return_groups else result

class SensorAdapter(nn.Module):
    """Continuous wavelength/availability-conditioned residual; no dataset-ID embedding."""
    def __init__(self,d):
        super().__init__()
        self.meta=nn.Sequential(nn.Linear(5,d),nn.SiLU(),nn.Linear(d,2*d))
        self.out=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,max(d//4,1)),nn.GELU(),nn.Linear(max(d//4,1),d))
    def forward(self,x,mask,wave):
        n=mask.sum(1).clamp_min(1);known=mask&(wave[...,1]>0)
        v=wave[...,0].masked_fill(~mask,0)
        mn=v.masked_fill(~mask,float("inf")).amin(1);mx=v.masked_fill(~mask,float("-inf")).amax(1)
        meta=torch.stack([n.float()/mask.shape[1],v.sum(1)/n,mn,mx,known.sum(1)/n],1).to(x)
        a,b=self.meta(meta).chunk(2,-1)
        return x+self.out(x)*(1+a[:,None])+b[:,None]

class LocalCrossBlock(nn.Module):
    """Simultaneous template/search cross-attention + local patch topology."""
    def __init__(self,d,heads):
        super().__init__()
        self.znorm=nn.LayerNorm(d);self.xnorm=nn.LayerNorm(d)
        self.z2x=nn.MultiheadAttention(d,heads,batch_first=True)
        self.x2z=nn.MultiheadAttention(d,heads,batch_first=True)
        self.local=nn.Conv2d(d,d,3,padding=1,groups=d)
        self.ff=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,d))
        self.prompt=nn.Linear(d,d)
    def forward(self,z,x,zp,xp,hz,wz,hx,wx):
        # Each directional update sees the previous stage, not an already-updated peer.
        zn=self.znorm(z+self.prompt(zp));xn=self.xnorm(x+self.prompt(xp))
        dz=self.x2z(zn,xn,xn,need_weights=False)[0]
        dx=self.z2x(xn,zn,zn,need_weights=False)[0]
        def upd(v,dv,h,w):
            u=v+dv; u=u+self.local(u.transpose(1,2).reshape(len(u),-1,h,w)).flatten(2).transpose(1,2)
            return u+self.ff(u)
        return upd(z,dz,hz,wz),upd(x,dx,hx,wx)

class VisualTemporal(nn.Module):
    """External, fixed-size per-sequence visual state; no write threshold or box history."""
    def __init__(self,d,h,k):
        super().__init__(); self.k=k;self.query=nn.Parameter(torch.randn(1,k,d)*.02)
        self.read=nn.MultiheadAttention(d,h,batch_first=True)
        self.write=nn.MultiheadAttention(d,h,batch_first=True)
        self.norm=nn.LayerNorm(d);self.qnorm=nn.LayerNorm(d)
        self.ff=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,d))
    def forward(self,x,state=None,valid=None):
        b,n,d=x.shape
        if state is None:
            state=x.new_zeros(b,self.k,d);valid=torch.zeros(b,dtype=torch.bool,device=x.device)
        if state.shape!=(b,self.k,d) or valid is None or valid.shape!=(b,): raise ValueError("invalid temporal state")
        v=valid[:,None,None].to(x)
        # Temporal validity is structural (sequence start), never a confidence threshold.
        state=state.masked_fill(~valid[:,None,None],0)
        x=self.norm(x+self.read(x,state,state,need_weights=False)[0]*v)
        q=self.query.expand(b,-1,-1)+state
        q=self.qnorm(q+self.write(q,x,x,need_weights=False)[0])
        q=q+self.ff(q)
        return x,q

class EnhancedConditioner(nn.Module):
    def __init__(self,c):
        super().__init__();d=c["dim"];self.c=c
        self.stem=BandStem(d,c["patch"],c["multiscale_stem"])
        self.groups=PairSpectralGroups(d,c["spectral_groups"],c["experts"],c["expert_topk"],c.get("group_entropy_weight",0.)) if c["group_fusion"] else None
        self.domain=SensorAdapter(d) if c["sensor_adapter"] else None
        self.pos=nn.Linear(2,d);self.norm=nn.LayerNorm(d)
        self.blocks=nn.ModuleList([LocalCrossBlock(d,c["heads"]) for _ in range(c["cross_depth"])])
        self.group_aware=c.get("temporal_group",False)
        self.group_prompts=None
        if c.get("group_prompts",False):
            from .group_interaction import GroupPromptInteraction
            self.group_prompts=nn.ModuleList([GroupPromptInteraction(d,c["heads"]) for _ in range(c["cross_depth"])])
        if c.get("temporal_kind","attention")=="ssm" and c["visual_tokens"]:
            from ..layers.temporal import StreamingVisualSSM
            self.temporal=StreamingVisualSSM(c)
        else:self.temporal=VisualTemporal(d,c["heads"],c["visual_tokens"]) if c["visual_tokens"] else None
        if c.get("enhanced_spectral_ssm",False):
            from ..layers.mixer import Mixer
            self.spectral=Mixer(dict(c,mixer="mamba",bidirectional=True))
            self.spectral_norm=nn.LayerNorm(d)
        else:self.spectral=None
        if c.get("rgb_prior",False):
            from .spatial_prior import SpatialPrior
            self.prior=SpatialPrior(c)
        else:self.prior=None
    def spectral_scan(self,p,mask,wave):
        if self.spectral is None:return p
        order=wave[...,0].masked_fill(~mask,float("inf")).argsort(dim=1,stable=True)
        tokens=p.mean(2);idx=order[...,None].expand_as(tokens)
        seq=tokens.gather(1,idx);valid=mask.gather(1,order)
        y=self.spectral(self.spectral_norm(seq),valid)
        y=torch.zeros_like(y).scatter(1,idx,y)
        return (p+y[:,:,None]).masked_fill(~mask[:,:,None,None],0)
    def encode_template(self,z,mask,wave):
        z,h,w=self.stem(z,mask,wave)
        return self.spectral_scan(z,mask,wave),h,w

    def forward(self,b):
        cached=b.get("template_cache")
        if cached is not None and self.training:
            raise ValueError("template cache is inference-only")
        z,hz,wz=cached if cached is not None else self.encode_template(b["z"],b["zm"],b["zw"])
        if cached is not None and (z.shape!=(*b["zm"].shape,hz*wz,self.c["dim"]) or z.device!=b["x"].device):
            raise ValueError("invalid template cache shape/device")
        x,hx,wx=self.stem(b["x"],b["xm"],b["xw"])
        x=self.spectral_scan(x,b["xm"],b["xw"])
        keep_groups=self.group_prompts is not None or self.group_aware
        if self.groups is not None:
            result=self.groups(z,x,b["zm"],b["xm"],b["zw"],b["xw"],hz,wz,return_groups=keep_groups)
            z,x,zp,xp,aux,stats=result[:6]
            if keep_groups:zg,xg,weights,center=result[6:]
        else:
            z=z.sum(1)/b["zm"].sum(1)[:,None,None];x=x.sum(1)/b["xm"].sum(1)[:,None,None]
            zp=torch.zeros_like(z);xp=torch.zeros_like(x);aux=x.new_zeros(());stats={}
        z=self.norm(z+zp+self.pos(grid(hz,wz,z.device,z.dtype)))
        x=self.norm(x+xp+self.pos(grid(hx,wx,x.device,x.dtype)))
        prior_z=prior_x=None
        if self.prior is not None:
            prior_z=self.prior(b["z"],b["zm"],b["zw"],hz,wz)
            prior_x=self.prior(b["x"],b["xm"],b["xw"],hx,wx)
            if not self.prior.taps:z=z+prior_z;x=x+prior_x
        if self.domain is not None:
            z=self.domain(z,b["zm"],b["zw"]);x=self.domain(x,b["xm"],b["xw"])
        for i,layer in enumerate(self.blocks):
            if self.prior is not None and self.prior.taps:z=z+prior_z[i];x=x+prior_x[i]
            z,x=layer(z,x,zp,xp,hz,wz,hx,wx)
            if self.group_prompts is not None:
                xg,x,xp=self.group_prompts[i](zg,xg,z,x,weights,hz,wz)
        next_state=None
        if self.temporal is not None:
            if self.group_aware:
                # Template group descriptors anchor slot semantics across observed frames.
                anchor=(zg*center[:,None,:,None]).sum(2)
                x,next_state=self.temporal(x,b.get("visual_state"),b.get("visual_valid"),
                                           group_maps=xg,template_groups=anchor)
            else:
                x,next_state=self.temporal(x,b.get("visual_state"),b.get("visual_valid"))
        return x,hx,wx,next_state,aux,stats
