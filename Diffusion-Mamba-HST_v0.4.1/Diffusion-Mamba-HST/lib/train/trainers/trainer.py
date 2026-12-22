"""Train only on declared train split. Exact epoch-boundary resume."""
import argparse, json, time
from pathlib import Path
import torch
from torch.utils.data import DataLoader,WeightedRandomSampler
from lib.config import load, merge, read, ROOT
from lib.train.data import PairDataset,ClipDataset,domain_sampling_weights
from lib.data import audit
from lib.models import make_model
from lib.train.actors import DMHSTActor
from lib.utils.runtime import *

def run(args):
    device=select_device(args.device); torch.set_num_threads(args.cpu_threads)
    c=load(args.config,args.variant,{"model.ssm_backend":args.backend,"train.epochs":args.epochs,"train.batch_size":args.batch_size,"train.workers":args.workers,"train.save_every":getattr(args,"save_every",None)})
    if device.type=="cpu" and c["model"]["ssm_backend"]=="native" and (c["model"]["mixer"]=="mamba" or any(c["model"].get(k) for k in ("spectral_ssm","temporal_ssm","enhanced_spectral_ssm"))): raise RuntimeError("native Mamba requires supported CUDA; use --backend reference for CPU checks only")
    if c["train"]["train_split"]!="train": raise ValueError("Training split must be named train; keep dev/test sealed")
    dataset=ClipDataset if c["data"].get("clip_len",1)>1 else PairDataset
    data=dataset(args.manifest,c["train"]["train_split"],c["data"])
    official=json.loads(Path(args.manifest).read_text()).get("protocol")=="training_validation"
    if official:
        from lib.data.protocol import verify_protocol
        verify_protocol(args.manifest,c["data"])
        if args.max_batches and not json.loads(Path(args.manifest).read_text()).get("synthetic",False):raise ValueError("official real run cannot truncate batches")
        if c["train"]["save_every"]!=1: raise ValueError("official protocol requires save_every=1")
        if c["train"].get("sampling","uniform")!="uniform": raise ValueError("official full coverage requires uniform sampling without replacement")
    sample_weights,domain_counts=(None,None)
    if c["train"].get("sampling","uniform")=="domain_balanced":
        sample_weights,domain_counts=domain_sampling_weights(data)
    # Verify frame path isolation prior to training. Use audit command --hash for content duplicates.
    audit_result=audit(args.manifest)
    if audit_result["cross_split_collisions"]: raise ValueError("cross-split path collisions; audit manifest")
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    if (out/"last.pt").exists() and not args.resume: raise FileExistsError("existing run; use --resume or new --out")
    seed_all(args.seed)
    digest=manifest_digest(args.manifest)
    synthetic=bool(json.loads(Path(args.manifest).read_text()).get("synthetic",False))
    if args.codec and c["model"]["object"]=="latent":
        co=torch.load(args.codec,map_location="cpu",weights_only=True)
        if co["manifest_sha256"]!=digest: raise ValueError("codec must be fitted on same manifest")
        if co.get("debug_max_batches") and not args.max_batches: raise ValueError("debug codec cannot enter full training")
    if args.resume:
        ck=torch.load(args.resume,map_location="cpu",weights_only=True)
        # Allow planned extension of epochs, not changes to other settings.
        old=merge(read(ROOT/"configs/base.yaml"),ck["config"]); old["train"]["epochs"]=c["train"]["epochs"]
        if old!=c or ck["manifest_sha256"]!=digest or ck["seed"]!=args.seed or ck.get("debug_max_batches",0)!=args.max_batches: raise ValueError("resume configuration/manifest/seed mismatch")
        model=make_model(c,codec_state=ck.get("codec")).to(device)
    else:
        if c["model"].get("rgb_prior") and not args.prior_weights: raise ValueError("H3_prior requires --prior-weights with a matching local ViT checkpoint")
        model=make_model(c,args.codec,prior_path=args.prior_weights).to(device)
    prior_sha256=ck.get("prior_sha256") if args.resume else (manifest_digest(args.prior_weights) if args.prior_weights else None)
    if args.resume and args.prior_weights: raise ValueError("resume uses checkpoint prior weights, not external weights")
    actor=DMHSTActor(model)
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=c["train"]["lr"],weight_decay=c["train"]["weight_decay"])
    amp=c["train"]["amp"] and device.type=="cuda"
    scaler=torch.amp.GradScaler("cuda",enabled=amp)
    start=1
    if args.resume:
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"]); scaler.load_state_dict(ck["scaler"])
        start=ck["epoch"]+1
    json_write(out/"run.json",{"config":c,"variant":args.variant,"seed":args.seed,"manifest_sha256":digest,"env":env_info(device),"params_trainable":sum(p.numel() for p in params),"params_total":sum(p.numel() for p in model.parameters()),"training_examples":len(data),"train_domain_counts":domain_counts,"prior_sha256":prior_sha256,"synthetic":synthetic})
    for epoch in range(start,c["train"]["epochs"]+1):
        actor.train(); seed_all(args.seed+epoch)
        g=torch.Generator().manual_seed(args.seed+epoch)
        sampler=WeightedRandomSampler(sample_weights,len(data),replacement=True,generator=torch.Generator().manual_seed(args.seed+epoch+100000)) if sample_weights is not None else None
        dl=DataLoader(data,batch_size=c["train"]["batch_size"],shuffle=sampler is None,sampler=sampler,num_workers=c["train"]["workers"],pin_memory=device.type=="cuda",worker_init_fn=worker_init,generator=g)
        total=0.; seen=0; valid=0; frames=0; pending=0; updates=0; t0=time.perf_counter();diag_mass=None;diag_entropy=0.;diag_n=0;diag_experts=None;loss_diags={};loss_counts={}
        opt.zero_grad(set_to_none=True)
        def flush():
            nonlocal pending,updates
            if not pending:return
            scaler.unscale_(opt)
            for par in params:
                if par.grad is not None:par.grad.div_(pending)
            torch.nn.utils.clip_grad_norm_(params,c["train"]["grad_clip"],error_if_nonfinite=True)
            scaler.step(opt);scaler.update();opt.zero_grad(set_to_none=True);updates+=1;pending=0
        for step,b in enumerate(dl):
            b=to_device(b,device)
            with torch.autocast(device_type=device.type,enabled=amp): loss,status=actor(b)
            if not torch.isfinite(loss): raise FloatingPointError(f"nonfinite loss epoch {epoch} step {step}")
            n=len(b["x"]);scaler.scale(loss*n).backward();pending+=n
            if (step+1)%c["train"].get("grad_accum",1)==0:flush()
            total+=float(loss.detach())*n; seen+=n; valid+=int(b["visible"].sum());frames+=b["visible"].numel()
            if (updates==1 and step+1==c["train"].get("grad_accum",1)) or (step+1)%500==0:
                print(json.dumps({"event":"train_progress","epoch":epoch,"batches":step+1,
                                  "samples":seen,"optimizer_updates":updates,"loss_mean":total/seen}),flush=True)
            # Detached aggregate across frames and clips; not part of the loss graph.
            for stat in status["frames"]:
                for name in ("diff_loss","localization_loss","diff_heat","diff_geometry","diff_background","diff_timestep"):
                    if name in stat:
                        loss_diags[name]=loss_diags.get(name,0.)+float(stat[name])*n
                        loss_counts[name]=loss_counts.get(name,0)+n
                if "group_mass" in stat:
                    mass=stat["group_mass"].float().sum(0).cpu()
                    diag_mass=mass if diag_mass is None else diag_mass+mass
                    diag_entropy+=float(stat["group_entropy"].sum()) if "group_entropy" in stat else 0.
                    diag_n+=len(stat["group_mass"])
                if stat.get("expert_dispatch"):
                    counts=torch.tensor(stat["expert_dispatch"])
                    diag_experts=counts if diag_experts is None else diag_experts+counts
            if args.max_batches and step+1>=args.max_batches: break
        flush()
        if official and not args.max_batches and seen!=len(data):raise RuntimeError("incomplete full-epoch eligible sample traversal")
        rec={"epoch":epoch,"loss":total/seen,"samples":seen,"frames":frames,"optimizer_updates":updates,"visible_fraction":valid/frames,"seconds":time.perf_counter()-t0,"debug_max_batches":args.max_batches}
        if diag_n:rec.update(group_mass=(diag_mass/diag_n).tolist(),group_entropy=diag_entropy/diag_n)
        if diag_experts is not None:rec["expert_dispatch"]=diag_experts.tolist()
        rec.update({k:v/loss_counts[k] for k,v in loss_diags.items()})
        print(json.dumps(rec),flush=True)
        with (out/"train.jsonl").open("a") as f: f.write(json.dumps(rec)+"\n")
        ck={"model":model.state_dict(),"codec":model.codec.state_dict() if model.codec else None,"optimizer":opt.state_dict(),"scaler":scaler.state_dict(),"epoch":epoch,"seed":args.seed,"config":c,"manifest_sha256":digest,"variant":args.variant,"debug_max_batches":args.max_batches,"synthetic_train":synthetic,"prior_sha256":prior_sha256}
        if epoch%c["train"]["save_every"]==0 or epoch==c["train"]["epochs"]:
            path=out/f"epoch_{epoch:03}.pt"
            if path.exists(): raise FileExistsError(f"refusing to overwrite epoch checkpoint {path}")
            atomic_save(ck,path)
        atomic_save(ck,out/"last.pt")

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",required=True); p.add_argument("--variant",default="KP3")
    p.add_argument("--config"); p.add_argument("--out",required=True); p.add_argument("--device",default="auto")
    p.add_argument("--backend",choices=["reference","native"]); p.add_argument("--seed",type=int,default=0)
    p.add_argument("--epochs",type=int); p.add_argument("--batch-size",type=int); p.add_argument("--workers",type=int)
    p.add_argument("--save-every",type=int); p.add_argument("--codec"); p.add_argument("--prior-weights"); p.add_argument("--resume"); p.add_argument("--cpu-threads",type=int,default=2)
    p.add_argument("--max-batches",type=int,default=0,help="DEBUG only")
    return p
if __name__=="__main__": run(parser().parse_args())
