"""One actual training batch and streaming inference; diagnostic only, no checkpoints."""
import argparse,time,json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from torch.utils.data._utils.collate import default_collate
from lib.config import load
from lib.train.data import PairDataset,ClipDataset
from lib.data import audit
from lib.models import make_model
from lib.train.actors import DMHSTActor
from lib.train.base_functions import build_train_loader
from lib.utils.runtime import select_device,seed_all,sync,to_device,json_write,env_info

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",required=True);p.add_argument("--config");p.add_argument("--out",required=True)
    p.add_argument("--variants",nargs="+",default=["KT3","KP0","KP1","KP2","KP3"])
    p.add_argument("--device",default="cuda");p.add_argument("--backend",choices=["reference","native"],default="native")
    p.add_argument("--batch-size",type=int);p.add_argument("--nfe",type=int,default=2);p.add_argument("--codec");p.add_argument("--prior-weights")
    p.add_argument("--domain",choices=["RedNIR","VIS","NIR"])
    a=p.parse_args();d=select_device(a.device);torch.set_num_threads(2)
    if audit(a.manifest)["cross_split_collisions"]:raise ValueError("cross-split path collision")
    rows=[]
    for variant in a.variants:
        seed_all(0);c=load(a.config,variant,{"model.ssm_backend":a.backend,"train.batch_size":a.batch_size})
        m=c["model"]
        if d.type=="cpu" and a.backend=="native" and (m["mixer"]=="mamba" or any(m.get(k) for k in ("spectral_ssm","temporal_ssm","enhanced_spectral_ssm"))):
            raise RuntimeError("native Mamba needs compatible CUDA; no fallback")
        if variant=="KPF4":
            from lib.train.data.kpf4_dataset import KPF4ClipDataset
            from lib.train.actors.kpf4 import KPF4Actor
            ds=KPF4ClipDataset(a.manifest,"train",c["data"])
            actor_cls=KPF4Actor
        else:
            ds=(ClipDataset if c["data"].get("clip_len",1)>1 else PairDataset)(a.manifest,"train",c["data"])
            actor_cls=DMHSTActor
        if variant == "KPF4" and a.domain:
            ids = [i for i, (si, _) in enumerate(ds.pairs) if ds.seqs[si]["domain"] == a.domain][:c["train"]["batch_size"]]
            if not ids: raise ValueError("no anchors for selected domain")
            b = to_device(default_collate([ds[i] for i in ids]), d)
        elif variant == "KPF4":
            # Match the production domain-homogeneous sampler. A plain DataLoader
            # can mix native 15/16/25-channel clips before model preflight.
            b = to_device(next(iter(build_train_loader(ds, None, c, 1, d))), d)
        else:
            b=to_device(next(iter(DataLoader(ds,batch_size=c["train"]["batch_size"],shuffle=False,num_workers=0))),d)
        if (m.get("rgb_prior") or variant=="KPF4") and not a.prior_weights:raise ValueError("prior weights required")
        model=make_model(c,a.codec,prior_path=a.prior_weights if m.get("rgb_prior") or variant=="KPF4" else None).to(d)
        opt=torch.optim.AdamW([x for x in model.parameters() if x.requires_grad],lr=c["train"]["lr"])
        if d.type=="cuda":torch.cuda.reset_peak_memory_stats(d)
        sync(d);t=time.perf_counter()
        amp=c["train"]["amp"] and d.type=="cuda"
        scaler=torch.amp.GradScaler("cuda",enabled=amp)
        with torch.autocast(device_type=d.type,enabled=amp):loss,_=actor_cls(model)(b)
        if not torch.isfinite(loss):raise FloatingPointError(variant+" loss")
        scaler.scale(loss).backward();scaler.unscale_(opt)
        grad=torch.nn.utils.clip_grad_norm_([x for x in model.parameters() if x.requires_grad],c["train"]["grad_clip"],error_if_nonfinite=True)
        scaler.step(opt);scaler.update();sync(d)
        train_s=time.perf_counter()-t
        peak=torch.cuda.max_memory_allocated(d)/2**20 if d.type=="cuda" else None
        model.eval()
        if variant=="KPF4":
            frame={key:(b[key][:,0] if key in ("x","xfc","xm","xw") else b[key])
                   for key in ("z","zfc","x","xfc","zm","xm","zw","xw")}
        else:
            frame={k:v[:,0] if b["x"].ndim==5 else v for k,v in b.items() if k not in ("target","visible")}
        if m.get("template_cache"):
            frame["template_cache"]=model.encode_template(frame["z"],frame["zm"],frame["zw"])
        pred,calls,state=model.predict(frame,a.nfe,return_state=True)
        if state is not None:
            frame.update(visual_state=state,visual_valid=torch.ones(len(pred),device=d,dtype=torch.bool))
            pred2,calls,state=model.predict(frame,a.nfe,return_state=True)
            if not torch.isfinite(pred2).all():raise FloatingPointError("streaming prediction")
        if not torch.isfinite(pred).all():raise FloatingPointError("prediction")
        row={"variant":variant,"domain":a.domain,"loss":float(loss.detach()),"grad_norm":float(grad),"seconds_train_step":train_s,"batch":list(b["x"].shape),
             "params_total":sum(x.numel() for x in model.parameters()),"params_trainable":sum(x.numel() for x in model.parameters() if x.requires_grad),
             "cuda_peak_training_mib":peak,"decoder_calls":calls,
             "template_cache_bytes":frame["template_cache"][0].numel()*frame["template_cache"][0].element_size() if "template_cache" in frame else 0,
             "cache_bytes":0 if state is None else sum(x.numel()*x.element_size() for x in (state if isinstance(state,tuple) else (state,)))}
        rows.append(row);print(json.dumps(row),flush=True)
        del model,opt,b,frame,state,loss,pred
        if d.type=="cuda":torch.cuda.empty_cache()
    json_write(a.out,{"diagnostic_only":True,"synthetic_manifest":bool(json.loads(Path(a.manifest).read_text()).get("synthetic")),"env":env_info(d),"rows":rows})

if __name__=="__main__":main()
