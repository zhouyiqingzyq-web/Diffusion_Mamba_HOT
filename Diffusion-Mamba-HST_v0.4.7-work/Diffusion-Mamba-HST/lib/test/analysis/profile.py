"""Model latency/peak memory and optional partial profiler FLOPs on fixed synthetic inputs."""
import argparse, time
import numpy as np
import torch
from lib.test.tracker import load_tracker
from lib.utils.runtime import *
def dummy(c,d,bands=None):
    cfg=c["data"]; n=cfg["max_bands"]; h=cfg["history"]
    z=torch.randn(1,n,cfg["template_size"],cfg["template_size"],device=d)
    x=torch.randn(1,n,cfg["search_size"],cfg["search_size"],device=d)
    bands=n if bands is None else bands
    if not 1<=bands<=n:raise ValueError("physical bands outside configured max_bands")
    mask=(torch.arange(n,device=d)<bands)[None]
    w=torch.zeros((1,n,2),device=d);w[0,:bands,0]=torch.linspace(.4,1,bands,device=d);w[0,:bands,1]=1
    z=z.masked_fill(~mask[:,:,None,None],0);x=x.masked_fill(~mask[:,:,None,None],0)
    return {"x":x,"z":z,"xm":mask,"zm":mask,"xw":w,"zw":w,"hist":torch.full((1,h,4),.5,device=d),"hm":torch.ones((1,h),device=d,dtype=torch.bool)}
@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--checkpoint",required=True);p.add_argument("--device",default="auto");p.add_argument("--nfe",type=int,default=4);p.add_argument("--warmup",type=int,default=5);p.add_argument("--repeats",type=int,default=30);p.add_argument("--out",required=True);p.add_argument("--flops",action="store_true");p.add_argument("--cpu-threads",type=int,default=2);p.add_argument("--bands",type=int);p.add_argument("--breakdown",action="store_true",help="separate synchronized encoder/context and denoiser diagnostic timings");p.add_argument("--disable-cache",action="store_true",help="diagnostic: disable equivalent template/visual affine caches on identical weights");a=p.parse_args()
    d=select_device(a.device);torch.set_num_threads(a.cpu_threads)
    model,c,ck=load_tracker(a.checkpoint,d)
    if a.disable_cache:
        model.c["decoder_condition_cache"]=False
        model.c["template_cache"]=False
    b=dummy(c,d,a.bands); gen=torch.Generator(device=d).manual_seed(0)
    if c["model"].get("template_cache",False):
        b["template_cache"]=model.encode_template(b["z"],b["zm"],b["zw"])
    def predict():
        _,calls,state=model.predict(b,a.nfe,gen,return_state=True)
        if state is not None:
            b["visual_state"]=state;b["visual_valid"]=torch.ones(len(b["x"]),device=d,dtype=torch.bool)
        return calls
    for _ in range(a.warmup): predict()
    sync(d)
    if d.type=="cuda":torch.cuda.reset_peak_memory_stats(d)
    ts=[]
    for _ in range(a.repeats):
        t=time.perf_counter();calls=predict();sync(d);ts.append((time.perf_counter()-t)*1000)
    peak=torch.cuda.max_memory_allocated(d)/2**20 if d.type=="cuda" else None
    partial=None
    if a.flops:
        acts=[torch.profiler.ProfilerActivity.CPU]
        if d.type=="cuda":acts.append(torch.profiler.ProfilerActivity.CUDA)
        with torch.profiler.profile(activities=acts,with_flops=True) as prof: predict();sync(d)
        partial=sum(int(x.flops or 0) for x in prof.key_averages())
    breakdown=None
    if a.breakdown:
        from unittest.mock import patch
        measurements={"context":[],"denoise":[]}
        def timer(name,fn):
            def wrapped(*args,**kwargs):
                sync(d);t=time.perf_counter();r=fn(*args,**kwargs);sync(d)
                measurements[name].append((time.perf_counter()-t)*1000)
                return r
            return wrapped
        # Separate diagnostic pass; per-call synchronizations excluded from primary latency.
        with patch.object(model,"context",timer("context",model.context)), patch.object(model,"denoise",timer("denoise",model.denoise)):
            for _ in range(a.repeats):predict()
        breakdown={"context_calls":len(measurements["context"]),"denoise_calls":len(measurements["denoise"]),
            "context_ms_per_frame":sum(measurements["context"])/a.repeats,
            "denoise_ms_per_frame":sum(measurements["denoise"])/a.repeats,
            "denoise_ms_per_call":float(np.mean(measurements["denoise"])),
            "warning":"separate synchronized diagnostic timings; excluded from primary latency"}
    state=b.get("visual_state")
    cache_bytes=0 if state is None else sum(v.numel()*v.element_size() for v in (state if isinstance(state,tuple) else (state,)))
    template_bytes=b["template_cache"][0].numel()*b["template_cache"][0].element_size() if "template_cache" in b else 0
    result={"template_cache_bytes":template_bytes,"template_initialization_excluded":bool(template_bytes),"cache_disabled_for_profile":a.disable_cache,
            "decoder_condition_cache":model.c.get("decoder_condition_cache",False),
            "visual_cache_bytes":cache_bytes,"physical_bands":int(b["xm"].sum()),"padded_bands":b["xm"].shape[1],"timing_breakdown":breakdown,"synthetic_inputs":True,"synthetic_train":ck.get("synthetic_train",False),"variant":ck["variant"],"params_total":sum(p.numel() for p in model.parameters()),"params_trainable":sum(p.numel() for p in model.parameters() if p.requires_grad),"decoder_calls":calls,"diffusion_nfe":calls if c["model"]["mode"]=="diffusion" else 0,"refinement_nfe":calls if c["model"]["mode"]=="refine" else 0,"mean_ms":float(np.mean(ts)),"p95_ms":float(np.percentile(ts,95)),"fps":1000/float(np.mean(ts)),"peak_allocated_mib":peak,"partial_profiler_flops":partial,"flops_warning":"Profiler counts only supported operators; selective scan/custom CUDA and other operations may be missing; not comparable as complete GFLOPs.","env":env_info(d),"debug_max_batches":ck.get("debug_max_batches",0)}
    json_write(a.out,result);print(result)
if __name__=="__main__":main()
