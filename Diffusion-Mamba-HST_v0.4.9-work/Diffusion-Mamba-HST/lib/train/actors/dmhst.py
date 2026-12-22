"""Actor owns target encoding, localization/diffusion supervision and causal clip unroll.
No parameters are registered here; the original model state_dict stays unchanged.
"""
import torch
import torch.nn.functional as F
from lib.utils.box_ops import grid_xy, iou_xywh, giou_xywh, box_to_points, points_to_box, masked_mean
from .base_actor import BaseActor

class DMHSTActor(BaseActor):
    def __call__(self, batch):
        loss=self.loss(batch)
        # Status contains detached per-frame group/expert diagnostics from conditioner.
        return loss, {"loss":loss.detach(), "frames":self.last_stats}

    def local_support(self,b,ctx):
        """Only positions whose exact center offset fits the decoder [-1,1] range."""
        g=grid_xy(ctx["h"],ctx["w"],b["target"].device)
        delta=(b["target"][:,None,:2]-g)*g.new_tensor([ctx["w"],ctx["h"]])
        return (delta.abs().amax(-1)<=1) & b["visible"][:,None]

    def diffusion_steps(self, batch, device):
        """Uniform diffusion training + optional exact configured DDIM-grid samples."""
        k=torch.randint(0,self.net.diff.steps,(batch,),device=device)
        prob=self.net.c.get("diffusion_grid_prob",0.)
        if prob>0:
            times=torch.as_tensor(self.net.diff.times(self.net.c.get("diffusion_train_nfe",4)),device=device)
            pick=times[torch.randint(len(times),(batch,),device=device)]
            k=torch.where(torch.rand(batch,device=device)<prob,pick,k)
        return k

    def response_target(self,b,ctx):
        box=b["target"];valid=b["visible"]
        h,w=ctx["h"],ctx["w"];g=grid_xy(h,w,box.device)
        heat=torch.exp(-((g-box[:,None,:2]).square().sum(-1))/(2*(self.net.c["heat_sigma"]/w)**2))*valid[:,None]
        index=((g-box[:,None,:2]).square().sum(-1)).argmin(1)
        if self.net.localization=="offset":
            heat=heat.scatter(1,index[:,None],valid[:,None].to(heat))
            off=((box[:,None,:2]-g)*box.new_tensor([w,h])).clamp(-1,1)
            field=torch.cat([off,box[:,None,2:].expand(-1,h*w,-1)*2-1],-1)
        else:field=box[:,None].expand(-1,h*w,-1)*2-1
        if self.net.c.get("response_style","legacy")=="local":
            # Background neither repeats target width/height nor reveals center direction.
            field=field.masked_fill(~self.local_support(b,ctx)[...,None],0)
        state=torch.cat([heat[...,None]*2-1,field*valid[:,None,None]],-1)
        return state,heat,index

    def target(self,b,ctx):
        box=b["target"]; valid=b["visible"]; n=self.net.shape(ctx)[1]
        if self.net.obj in ("response","residual"):
            state,_,_=self.response_target(b,ctx)
            if self.net.obj=="residual": state=(state-ctx["base"].detach())/2
            return state
        if self.net.obj=="latent": return self.net.codec.encode(box).detach()
        if self.net.obj=="points": return box_to_points(box)
        if self.net.obj=="trajectory": return torch.cat([ctx["hist"].clamp(0,1)*2-1,box[:,None]*2-1],1)
        return box[:,None].expand(-1,n,-1)*2-1

    def box_loss(self,p,score,b,ctx):
        p=self.net.full_state(p,ctx); valid=b["visible"]; target=b["target"]
        if self.net.obj in ("response","residual"):
            _,hm,index=self.response_target(b,ctx)
            if self.net.localization=="offset":
                logits=p[...,0].float()*8; prob=logits.sigmoid()
                positive=hm.eq(1)
                focal=-((1-prob).square()*F.logsigmoid(logits)*positive+(1-hm).pow(4)*prob.square()*F.logsigmoid(-logits)*(~positive))
                # Average negatives to avoid absent-frame loss scaling with grid size.
                heat_loss=(focal*positive).sum()/positive.sum().clamp_min(1)+(focal*(~positive)).sum()/(~positive).sum().clamp_min(1)
                if self.net.c.get("response_style","legacy")=="local":
                    boxes=self.net.decode_response(p,ctx)
                    support=self.local_support(b,ctx)
                    return heat_loss+5*masked_mean((boxes-target[:,None]).abs(),support)+2*masked_mean(1-giou_xywh(boxes,target[:,None]),support)
                boxes=self.net.decode_response(p,ctx)[torch.arange(len(p),device=p.device),index]
                return heat_loss+5*masked_mean((boxes-target).abs(),valid)+2*masked_mean(1-giou_xywh(boxes,target),valid)
            heat_loss=F.binary_cross_entropy_with_logits(p[...,0]*8,hm)
            boxes=self.net.decode_response(p,ctx)
            # Supervise all spatial positions, weighted to emphasize true center.
            weights=(hm+.05)*valid[:,None]
            reg=((boxes-target[:,None]).abs().mean(-1)*weights).sum()/weights.sum().clamp_min(1)
            overlap=((1-iou_xywh(boxes,target[:,None]))*weights).sum()/weights.sum().clamp_min(1)
            return heat_loss+5*reg+2*overlap
        if self.net.obj=="points":
            boxes=points_to_box(p)
            return 5*masked_mean((boxes-target).abs(),valid)+2*masked_mean(1-giou_xywh(boxes,target),valid)+masked_mean((p-box_to_points(target)).abs(),valid)
        if self.net.obj=="latent": boxes=self.net.codec.decode(p)[:,None]
        elif self.net.obj=="trajectory": boxes=(p[:,-1:]+1)/2
        else: boxes=(p+1)/2
        reg=masked_mean((boxes-target[:,None]).abs(),valid)
        quality=iou_xywh(boxes,target[:,None])
        loss=5*reg+2*masked_mean(1-quality,valid)
        if score is not None: loss=loss+F.binary_cross_entropy_with_logits(score,quality.detach()*valid[:,None])
        return loss

    def loss(self,b):
        # Clip dimension is explicit: B,T,C,H,W. Single frame API remains unchanged.
        if b["x"].ndim==5:
            state=None;losses=[];stats=[]
            frame_keys=("z","x","zm","xm","zw","xw","hist","hm","target","visible")
            if set(b)!=set(frame_keys):
                raise ValueError(f"unexpected clip batch keys: {sorted(set(b).symmetric_difference(frame_keys))}")
            for t in range(b["x"].shape[1]):
                frame={k:b[k][:,t] for k in frame_keys}
                if state is not None:
                    frame["visual_state"]=state
                    frame["visual_valid"]=torch.ones(len(frame["x"]),dtype=torch.bool,device=frame["x"].device)
                ctx=self.net.context(frame)
                losses.append(self.loss_frame(frame,ctx));stats.append(ctx["stats"])
                state=ctx["next_state"]
            self.last_stats=stats
            return torch.stack(losses).mean()
        ctx=self.net.context(b);self.last_stats=[ctx["stats"]]
        return self.loss_frame(b,ctx)

    def loss_frame(self,b,ctx):
        clean=self.target(b,ctx)
        if self.net.mode=="refine":
            p=torch.zeros_like(clean); losses=[]
            for _ in range(self.net.c.get("refine_steps",4)):
                p,score=self.net.denoise(p,torch.zeros(len(p),device=p.device,dtype=torch.long),ctx)
                losses.append(self.box_loss(p,score,b,ctx))
            return torch.stack(losses).mean()+self.net.c.get("router_weight",0.)*ctx["aux"]
        if self.net.mode in ("direct","prior"):
            p,score=self.net.direct(ctx)
            loss=self.box_loss(p,score,b,ctx)
            # Prior variant: auxiliary diffusion training, same deterministic inference.
            if self.net.mode=="direct":
                if self.net.base is not None: loss=loss+self.box_loss(torch.zeros_like(p),None,b,ctx)
                return loss+self.net.c.get("router_weight",0.)*ctx["aux"]
        else: loss=clean.new_zeros(())
        eps=torch.randn_like(clean)
        if self.net.framework=="flow":
            s=torch.rand(len(clean),device=clean.device)
            k=s*(self.net.diff.steps-1)
            mix=s[:,None,None]
            noisy=(1-mix)*eps+mix*clean
            pred_target=clean-eps
        else:
            k=self.diffusion_steps(len(clean),clean.device)
            noisy=self.net.diff.noise(clean,k,eps)
            a=self.net.diff.coeff(k,clean)
            pred_target=eps if self.net.prediction=="eps" else (a.sqrt()*eps-(1-a).sqrt()*clean if self.net.prediction=="v" else clean)
        sc=None
        if self.net.self_proj is not None and torch.rand((),device=noisy.device)<self.net.c.get("self_condition_prob",.5):
            with torch.no_grad():
                first,_=self.net.denoise(noisy,k,ctx)
                sc=self.net.clean_from_raw(first,noisy,k).detach()
        raw,score=self.net.denoise(noisy,k,ctx,sc)
        pred=self.net.clean_from_raw(raw,noisy,k)
        if self.net.obj in ("response","residual"):
            regmask=b["visible"][:,None].expand(-1,clean.shape[1])
            if self.net.localization=="offset":
                _,_,idx=self.response_target(b,ctx)
                regmask=regmask&(torch.arange(clean.shape[1],device=clean.device)[None]==idx[:,None])
            valid=torch.cat([torch.ones_like(clean[...,:1],dtype=torch.bool),regmask[...,None].expand(-1,-1,4)],-1)
        elif self.net.obj=="trajectory": valid=self.net.mask(ctx)&b["visible"][:,None]
        else: valid=b["visible"]
        if self.net.c.get("response_style","legacy")=="local":
            # Channel-normalized FP32 losses. Separate geometry foreground and neutral
            # background prevent sparse target cells being diluted by 256 heat positions.
            err=(raw.float()-pred_target.float()).square()
            _,hm,_=self.response_target(b,ctx)
            local=self.local_support(b,ctx)
            heat_loss=masked_mean(err[...,0],hm)+masked_mean(err[...,0],1-hm)
            geometry_loss=masked_mean(err[...,1:],local)
            background_loss=masked_mean(err[...,1:],~local)
            diff_loss=heat_loss+geometry_loss+.1*background_loss
            ctx["stats"].update(diff_heat=heat_loss.detach(),diff_geometry=geometry_loss.detach(),
                                diff_background=background_loss.detach())
        else:
            diff_loss=masked_mean((raw-pred_target).square(),valid)
        loc_loss=self.box_loss(pred,score,b,ctx)
        ctx["stats"].update(diff_loss=diff_loss.detach(),localization_loss=loc_loss.detach(),
                            diff_timestep=k.detach().float().mean())
        loss=loss+self.net.c["diff_weight"]*diff_loss+loc_loss
        if self.net.base is not None: loss=loss+self.box_loss(torch.zeros_like(pred),None,b,ctx)
        return loss+self.net.c.get("router_weight",0.)*ctx["aux"]

