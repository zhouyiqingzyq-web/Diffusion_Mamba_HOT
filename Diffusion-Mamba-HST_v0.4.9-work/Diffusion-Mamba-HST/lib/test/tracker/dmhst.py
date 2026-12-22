"""Stateful one-pass tracking; no evaluation or training logic in this module."""
import time
import numpy as np
import torch
from lib.config import validate
from lib.models import make_model
from lib.data import decode,crop,crop_spec,crop_spec_kpf4,from_crop,history_tensor
from lib.utils.runtime import to_device,sync
from lib.utils.runtime import source_digest
from lib.config import ROOT

def load_tracker(path,device):
    ck=torch.load(path,map_location="cpu",weights_only=True)
    if ck.get("variant")=="KPF4" and ck.get("code_sha256")!=source_digest(ROOT):
        raise ValueError("KPF4 checkpoint/source digest mismatch")
    c=validate(ck["config"])
    m=c["model"]
    if device.type=="cpu" and m["ssm_backend"]=="native" and (m["mixer"]=="mamba" or m.get("spectral_ssm") or m.get("temporal_ssm") or m.get("enhanced_spectral_ssm")): raise RuntimeError("native Mamba checkpoint requires compatible CUDA; do not swap backends after training")
    model=make_model(c,codec_state=ck.get("codec")).to(device)
    if m.get("backbone_kind")=="kpf4_dssab":model.conditioner.vit.freeze_early()
    model.load_state_dict(ck["model"]); model.eval()
    return model,c,ck

def init_tracker(s,cfg):
    cube,m,w=decode(s,0,cfg["max_bands"])
    first=s["boxes"][0].copy()
    spec_fn=crop_spec_kpf4 if cfg.get("sampling_protocol") in ("kpf4_causal_all_anchors", "kpf4_causal_fixed3") else crop_spec
    z=crop(cube,spec_fn(first,cfg["template_factor"]),cfg["template_size"])
    return z,m,w,first

def prepare_frame(s,i,cfg,z,zm,zw,previous,hist):
    cube,xm,xw=decode(s,i,cfg["max_bands"])
    image_hw=tuple(cube.shape[-2:])
    spec_fn=crop_spec_kpf4 if cfg.get("sampling_protocol") in ("kpf4_causal_all_anchors", "kpf4_causal_fixed3") else crop_spec
    spec=spec_fn(previous,cfg["search_factor"])
    x=crop(cube,spec,cfg["search_size"])
    h,hm=history_tensor(hist,spec,cfg["history"])
    b=dict(z=z,zm=zm,zw=zw,x=x,xm=xm,xw=xw,hist=h,hm=hm)
    return {k:v.unsqueeze(0) for k,v in b.items()},spec,image_hw

def clip_box_to_image(box, image_hw):
    """Keep the next search crop in the image coordinate domain.

    This is a geometric validity bound, independent of score or motion. It is
    used by KPF3 only; historical checkpoint inference remains unchanged.
    """
    h,w=map(float,image_hw)
    x,y,bw,bh=map(float,box)
    if not np.isfinite([x,y,bw,bh]).all() or min(h,w)<=0:
        raise FloatingPointError("nonfinite prediction or invalid frame dimensions")
    cx=np.clip(x+bw/2,0,w);cy=np.clip(y+bh/2,0,h)
    bw=np.clip(bw,1,w);bh=np.clip(bh,1,h)
    return np.asarray([np.clip(cx-bw/2,0,w-bw),np.clip(cy-bh/2,0,h-bh),bw,bh],np.float32)

class OnlineTracker:
    """Per-sequence owner of template, predicted boxes, temporal cache and RNG.

    initialize() accepts the first annotation only; track() receives no GT.
    A sequence's frame metadata is copied without annotation fields.
    """
    def __init__(self,model,cfg,device,nfe=1,seed=0):
        self.model=model;self.cfg=cfg;self.device=device;self.nfe=nfe;self.seed=seed
        self.sequence=None

    @torch.no_grad()
    def initialize(self,s,first_box,warmup=0):
        # Keep only decoding metadata; no future GT or validity enters runtime.
        self.sequence={k:v for k,v in s.items() if k not in ("boxes","valid","gt","absence")}
        self.z,self.zm,self.zw,first=init_tracker(dict(self.sequence,boxes=np.asarray(first_box)[None]),self.cfg)
        self.gen=torch.Generator(device=self.device).manual_seed(self.seed)
        self.template_cache=None
        # Cache only pre-pair stem/spectral tokens. Dynamic grouping and matching
        # still run against each new search frame. Reinitialize resets all caches.
        if getattr(self.model,"c",{}).get("template_cache",False):
            self.template_cache=self.model.encode_template(self.z.unsqueeze(0).to(self.device),
                    self.zm.unsqueeze(0).to(self.device),self.zw.unsqueeze(0).to(self.device))
        if warmup:
            b,_,_=prepare_frame(self.sequence,0,self.cfg,self.z,self.zm,self.zw,first,[first]);b=to_device(b,self.device)
            if self.template_cache is not None:b["template_cache"]=self.template_cache
            for _ in range(warmup):self.model.predict(b,self.nfe,self.gen)
            sync(self.device);self.gen.manual_seed(self.seed)
        self.previous=first.copy();self.history=[first.copy()];self.state=None;self.next_index=1
        return first

    @torch.no_grad()
    def track(self,index):
        if self.sequence is None:raise RuntimeError("initialize before track")
        if index!=self.next_index:raise ValueError("online tracker requires consecutive frame order")
        sync(self.device);tic=time.perf_counter()
        b,spec,image_hw=prepare_frame(self.sequence,index,self.cfg,self.z,self.zm,self.zw,self.previous,self.history)
        b=to_device(b,self.device);sync(self.device);t1=time.perf_counter()
        if self.template_cache is not None:b["template_cache"]=self.template_cache
        if self.state is not None:
            b["visual_state"]=self.state;b["visual_valid"]=torch.ones(len(b["x"]),device=self.device,dtype=torch.bool)
        bpred,calls,state=self.model.predict(b,self.nfe,self.gen,return_state=True);sync(self.device);t2=time.perf_counter()
        pred=from_crop(bpred[0].float().cpu().numpy(),spec)
        if not np.isfinite(pred).all():raise FloatingPointError(f"nonfinite prediction {self.sequence['id']} frame {index}")
        if getattr(self.model,"c",{}).get("backbone_kind") in ("hierarchical_joint","kpf4_dssab"):
            pred=clip_box_to_image(pred,image_hw)
        self.state=state;self.previous=pred.copy()
        self.history.append(pred.copy());self.history=self.history[-self.cfg["history"]:]
        self.next_index+=1
        return pred,(time.perf_counter()-tic)*1000,(t2-t1)*1000,calls

@torch.no_grad()
def track_sequence(model,s,cfg,device,nfe,seed,warmup,return_init_timing=False):
    tracker=OnlineTracker(model,cfg,device,nfe,seed)
    sync(device); init_start=time.perf_counter()
    first=tracker.initialize(s,s["boxes"][0],warmup)
    sync(device); init_ms=(time.perf_counter()-init_start)*1000
    predictions=[first];wall_ms=[];model_ms=[];ncalls=[]
    if device.type=="cuda":torch.cuda.reset_peak_memory_stats(device)
    for i in range(1,len(s["paths"])):
        pred,wall,forward,calls=tracker.track(i)
        predictions.append(pred);wall_ms.append(wall);model_ms.append(forward);ncalls.append(calls)
    mem=torch.cuda.max_memory_allocated(device)/2**20 if device.type=="cuda" else None
    result=(np.stack(predictions),wall_ms,model_ms,ncalls,mem)
    return result+(init_ms,) if return_init_timing else result
