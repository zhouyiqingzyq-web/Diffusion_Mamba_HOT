"""Target-conditioned neural model, denoising and localization readout.
Training supervision is in lib.train.actors.dmhst.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F
from lib.utils.box_ops import grid_xy, points_to_box
from .backbones.legacy import Conditioner
from .layers.mixer import Mixer
from .decoders.legacy import DenoiseBlock
from .decoders.diffusion import Diffusion

class Tracker(nn.Module):
    def __init__(self,c,codec=None):
        super().__init__(); self.c=c; self.obj=c["object"]; self.mode=c["mode"]; d=c["dim"]
        self.multi_condition=c.get("backbone_kind") in ("hierarchical_joint", "kpf4_dssab")
        if c.get("backbone_kind")=="kpf4_dssab":
            from .backbones.spectral_spatial_adapter import KPF4Conditioner
            self.conditioner=KPF4Conditioner(c)
        elif self.multi_condition:
            from .backbones.joint_transformer import JointConditioner
            self.conditioner=JointConditioner(c)
        elif c.get("encoder","legacy")=="enhanced":
            from .backbones.hsi import EnhancedConditioner
            self.conditioner=EnhancedConditioner(c)
        else:self.conditioner=Conditioner(c)
        self.diff=Diffusion(c["diff_steps"])
        self.framework=c.get("framework","ddim"); self.prediction=c.get("prediction","x0")
        self.n_tokens=c["candidates"]; self.localization=c.get("localization","field")
        self.codec=None
        if self.obj=="latent":
            if codec is None: raise ValueError("latent object requires frozen trained codec")
            self.codec=codec; self.codec.requires_grad_(False)
        if self.obj in ("response","residual"): channels=5
        elif self.obj=="latent": channels=c["latent_dim"]
        elif self.obj=="points": channels=2
        else: channels=4
        self.channels=channels
        self.in_state=nn.Linear(channels,d); self.pos=nn.Linear(2,d)
        self.time=nn.Sequential(nn.Linear(64,d),nn.SiLU(),nn.Linear(d,d))
        self.query=nn.Parameter(torch.randn(1,max(self.n_tokens,c["history"]+1,5 if self.obj=="points" else 0),d)*.02) if self.obj not in ("response","residual") else None
        self.state_hist=nn.Linear(4,d) if self.obj=="trajectory" else None
        self.deep_condition=c.get("decoder_style","legacy")=="layerwise"
        self.memory=None
        if self.multi_condition:
            from .decoders.multi_condition import MemoryAssembler, MultiConditionLayer
            self.memory=MemoryAssembler(d,c["spectral_groups"],c["decoder_memory_pool"])
            self.blocks=nn.ModuleList(MultiConditionLayer(c) for _ in range(c["layers"]))
        elif self.deep_condition:
            from .decoders.conditional import ConditionalLayer
            self.blocks=nn.ModuleList([ConditionalLayer(c,Mixer(c) if c.get("spatial_mixer",True) else None) for _ in range(c["layers"])])
        else: self.blocks=nn.ModuleList([DenoiseBlock(c) for _ in range(c["layers"])])
        self.self_proj=nn.Linear(channels,d,bias=False) if c.get("self_condition",False) else None
        bounded=self.mode!="diffusion" or (self.framework=="ddim" and self.prediction=="x0")
        self.out=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,channels),nn.Tanh() if bounded else nn.Identity())
        self.base=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,5),nn.Tanh()) if self.obj=="residual" else None
        self.base_in=nn.Linear(5,d) if self.obj=="residual" else None
        self.condition_mode=c.get("condition_mode","add")
        self.cond_concat=nn.Linear(2*d,d) if self.condition_mode=="concat" else None
        self.cond_film=nn.Linear(d,2*d) if self.condition_mode=="film" else None
        self.cond_cross=nn.MultiheadAttention(d,c["heads"],batch_first=True) if self.condition_mode=="cross" else None
        if self.condition_mode not in ("add","concat","film","cross","token","layer_modulated"): raise ValueError("invalid condition_mode")
        self.score=nn.Linear(d,1) if self.obj=="box" else None
    @torch.no_grad()
    def encode_template(self,z,mask,wave):
        if self.training or not self.c.get("template_cache",False):
            raise ValueError("template cache requires eval mode and explicit configuration")
        return self.conditioner.encode_template(z,mask,wave)

    def context(self,b):
        result=self.conditioner(b)
        if self.multi_condition:
            ctx=dict(result)
            ctx.update(hist=b.get("hist"),hm=b.get("hm"),
                       base=self.base(result["feat"]) if self.base is not None else None)
            ctx["memory"]=self.memory(result)
            if self.c.get("decoder_condition_cache",False):
                visual=ctx["feat"]+self.base_in(ctx["base"]) if ctx["base"] is not None else ctx["feat"]
                ctx["multi_cache"]=[layer.prepare(visual,ctx["memory"]) for layer in self.blocks]
            return ctx
        if len(result)==3:
            feat,h,w=result;state=None;aux=feat.new_zeros(());stats={}
        else: feat,h,w,state,aux,stats=result
        ctx={"feat":feat,"h":h,"w":w,"hist":b["hist"],"hm":b["hm"],"base":self.base(feat) if self.base is not None else None,
             "next_state":state,"aux":aux,"stats":stats}
        if self.c.get("decoder_condition_cache",False):
            # F is fixed across denoising calls. Cache differentiable layer-specific
            # visual affine projections once; diffusion-time modulation stays per call.
            ctx["decoder_affine"]=[layer.cond(feat) for layer in self.blocks]
        return ctx
    def shape(self,ctx):
        b,n,_=ctx["feat"].shape
        if self.obj in ("response","residual"): return (b,n,5)
        if self.obj=="trajectory": return (b,self.c["history"]+1,4)
        if self.obj=="points": return (b,5,2)
        return (b,self.n_tokens,self.channels)
    def mask(self,ctx):
        if self.obj!="trajectory": return None
        return torch.cat((ctx["hm"],torch.ones_like(ctx["hm"][:,:1])),dim=1)
    def response_target(self,b,ctx):
        from lib.train.actors import DMHSTActor
        return DMHSTActor(self).response_target(b,ctx)
    def decode_response(self,state,ctx):
        if self.localization=="field": return (state[...,1:]+1)/2
        g=grid_xy(ctx["h"],ctx["w"],state.device)
        center=g+state[...,1:3]/state.new_tensor([ctx["w"],ctx["h"]])
        return torch.cat([center.clamp(0,1),(state[...,3:]+1)/2],-1)

    def target(self,b,ctx):
        from lib.train.actors import DMHSTActor
        return DMHSTActor(self).target(b,ctx)
    def emb_t(self,t):
        freqs=torch.exp(-math.log(10000)*torch.arange(32,device=t.device)/32)
        y=t.float()[:,None]*freqs[None]; return self.time(torch.cat([y.sin(),y.cos()],-1))
    def denoise(self,state,t,ctx,self_cond=None):
        if self.multi_condition:
            h,w=ctx["h"],ctx["w"]
            if state.shape[1]!=h*w:raise ValueError("dense state/grid mismatch")
            x=self.in_state(state)+self.pos(grid_xy(h,w,state.device).to(state))
            visual=ctx["feat"]
            if ctx["base"] is not None:
                x=x+self.base_in(ctx["base"])
                visual=visual+self.base_in(ctx["base"])
            time=self.emb_t(t)
            for i,layer in enumerate(self.blocks):
                axis="row" if i%2==0 else "column"
                cache=ctx["multi_cache"][i] if "multi_cache" in ctx else None
                x=layer(x,time,visual,ctx["memory"],(h,w),axis,cache)
            return self.out(x),None
        f=ctx["feat"]; b,n,_=state.shape
        x=self.in_state(state)
        if self.self_proj is not None: x=x+self.self_proj(torch.zeros_like(state) if self_cond is None else self_cond)
        dense=self.obj in ("response","residual")
        if dense:
            visual=f
            if self.base_in is not None: x=x+self.base_in(ctx["base"])
        else:
            x=x+self.query[:,:n]
            visual=f.mean(1,keepdim=True).expand(-1,n,-1)
            if self.obj in ("box","trajectory","points"):
                grid=(state[...,:2]*2 if self.obj=="points" else state[...,:2]).clamp(-1,1).unsqueeze(2)
                fmap=f.transpose(1,2).reshape(b,-1,ctx["h"],ctx["w"])
                visual=visual+F.grid_sample(fmap,grid,align_corners=False,padding_mode="border").squeeze(-1).transpose(1,2)
            if self.obj=="trajectory":
                h=torch.cat([ctx["hist"],torch.zeros_like(ctx["hist"][:,:1])],1)
                x=x+self.state_hist(h)
        mode=self.condition_mode
        if mode=="add": x=x+visual
        elif mode=="concat": x=self.cond_concat(torch.cat([x,visual],-1))
        elif mode=="film":
            scale,shift=self.cond_film(f.mean(1)).chunk(2,-1)
            x=x*(1+scale[:,None])+shift[:,None]
        elif mode=="cross": x=x+self.cond_cross(x,f,f,need_weights=False)[0]
        mask=self.mask(ctx)
        if mask is not None: x=x*mask[...,None]
        # Optional permutation only for decoded spatial tokens; undo before readout.
        order=None
        if dense and not self.deep_condition and self.c.get("scan_order","raster")=="zigzag":
            ids=torch.arange(n,device=x.device).reshape(ctx["h"],ctx["w"]).clone()
            ids[1::2]=ids[1::2].flip(1); order=ids.flatten()
            x=x[:,order]
        prefix=0
        if mode=="token":
            cond=f if order is None else f[:,order]
            prefix=cond.shape[1]
            x=torch.cat([cond,x],1)
            if mask is not None: mask=torch.cat([torch.ones((b,prefix),dtype=torch.bool,device=x.device),mask],1)
        time=self.emb_t(t)
        for i,layer in enumerate(self.blocks):
            if self.deep_condition:
                scan=self.c.get("scan_order","raster")
                axis=("row" if i%2==0 else "column") if scan=="axial" else ("row" if scan=="zigzag" else "raster")
                x=layer(x,time,mask,visual,(ctx["h"],ctx["w"]) if dense else None,axis,
                        visual_affine=ctx["decoder_affine"][i] if "decoder_affine" in ctx else None)
            else: x=layer(x,time,mask)
        if prefix: x=x[:,prefix:]
        if order is not None: x=x[:,order.argsort()]
        return self.out(x), self.score(x).squeeze(-1) if self.score is not None else None
    def direct(self,ctx):
        state=ctx["feat"].new_zeros(self.shape(ctx))
        return self.denoise(state,torch.zeros(state.shape[0],device=state.device,dtype=torch.long),ctx)
    def full_state(self,p,ctx):
        return (ctx["base"]+2*p).clamp(-1,1) if self.obj=="residual" else p
    def box_loss(self,p,score,b,ctx):
        from lib.train.actors import DMHSTActor
        return DMHSTActor(self).box_loss(p,score,b,ctx)
    def clean_from_raw(self,raw,noisy,k):
        if self.framework=="flow":
            s=(k/(self.diff.steps-1)).reshape(-1,1,1).to(raw)
            return (noisy+(1-s)*raw).clamp(-1,1)
        a=self.diff.coeff(k,noisy)
        if self.prediction=="eps": return ((noisy-(1-a).sqrt()*raw)/a.sqrt().clamp_min(1e-6)).clamp(-1,1)
        if self.prediction=="v": return (a.sqrt()*noisy-(1-a).sqrt()*raw).clamp(-1,1)
        return raw

    def loss(self,b):
        """Compatibility API. New training entry uses DMHSTActor directly."""
        from lib.train.actors import DMHSTActor
        actor=DMHSTActor(self)
        loss,status=actor(b)
        self.last_stats=status["frames"]
        return loss

    def loss_frame(self,b,ctx):
        from lib.train.actors import DMHSTActor
        return DMHSTActor(self).loss_frame(b,ctx)
    @torch.no_grad()
    def predict(self,b,nfe=1,generator=None,return_state=False):
        ctx=self.context(b)
        if self.mode in ("direct","prior"):
            raw,score=self.direct(ctx); calls=1
        elif self.mode=="refine":
            if not 1<=nfe<=self.c.get("refine_steps",4):raise ValueError("NFE exceeds trained refinement budget")
            raw=ctx["feat"].new_zeros(self.shape(ctx))
            for _ in range(nfe):raw,score=self.denoise(raw,torch.zeros(len(raw),device=raw.device,dtype=torch.long),ctx)
            calls=nfe
        else:
            score=None;sc=None
            def fn(x,t):
                nonlocal score,sc
                p,score=self.denoise(x,t,ctx,sc)
                if self.self_proj is not None:sc=self.clean_from_raw(p,x,t)
                return p
            if self.framework=="flow":
                if not 1<=nfe<=self.diff.steps: raise ValueError("invalid NFE")
                raw=torch.randn(self.shape(ctx),device=ctx["feat"].device,generator=generator)
                for i in range(nfe):
                    t=torch.full((len(raw),),i/nfe*(self.diff.steps-1),device=raw.device)
                    raw=raw+fn(raw,t)/nfe
                raw=raw.clamp(-1,1)
            else:
                def x0_fn(x,t): return self.clean_from_raw(fn(x,t),x,t)
                raw=self.diff.sample(self.shape(ctx),ctx["feat"].device,x0_fn,nfe,generator)
            calls=nfe
        raw=self.full_state(raw,ctx)
        if self.obj in ("response","residual"):
            inds=raw[...,0].argmax(1); box=self.decode_response(raw,ctx)[torch.arange(len(raw),device=raw.device),inds]
        elif self.obj=="latent": box=self.codec.decode(raw)
        elif self.obj=="points": box=points_to_box(raw)
        elif self.obj=="trajectory": box=(raw[:,-1]+1)/2
        else:
            idx=score.argmax(1)
            box=(raw[torch.arange(len(raw),device=raw.device),idx]+1)/2
        box=torch.cat([box[:,:2].clamp(0,1),box[:,2:].clamp(1e-3,1)],1)
        return (box,calls,ctx["next_state"]) if return_state else (box,calls)
