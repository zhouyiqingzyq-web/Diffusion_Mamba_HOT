"""Monitor atomically published epoch checkpoints; one independent OPE job at a time."""
import argparse,csv,fcntl,json,math,os,subprocess,sys,tempfile,time
from pathlib import Path
import numpy as np
from lib.data import load_manifest
from lib.data.protocol import verify_protocol
from lib.utils.runtime import json_write

def sha256(path):
    import hashlib
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b""):h.update(chunk)
    return h.hexdigest()

def read_json(path):return json.loads(Path(path).read_text())

def identity(a,ckpt,epoch):
    return {"manifest_sha256":sha256(a.manifest),"checkpoint_sha256":sha256(ckpt),
            "checkpoint":str(ckpt.resolve()),"epoch":epoch,"variant":a.variant,
            "seed":a.seed,"device":a.device,"requested_nfe":a.nfe}

def validate_artifacts(directory,ident,seqs):
    r=read_json(directory/"metrics.json");p=r["protocol"];m=r["metrics"]
    expected={"split":"validation","checkpoint_epoch":ident["epoch"],"variant":ident["variant"],
              "seed":ident["seed"],"train_seed":ident["seed"],"checkpoint":ident["checkpoint"],
              "manifest_sha256":ident["manifest_sha256"],"debug_max_batches":0}
    if any(p.get(k)!=v for k,v in expected.items()):raise ValueError("evaluation protocol mismatch")
    rows=r["sequences"]+r["skipped"]
    if len(rows)!=len(seqs) or {s["id"] for s in rows}!={s["id"] for s in seqs}:
        raise ValueError("incomplete validation coverage")
    for key in ("AUC","DP20","mean_iou"):
        if not math.isfinite(m[key]) or not 0<=m[key]<=1:raise ValueError("invalid "+key)
    compatible=r.get("ostrack_hot2023_compatible",{})
    cm=compatible.get("metrics",{})
    if len(compatible.get("sequences",[]))!=len(seqs):
        raise ValueError("incomplete OSTrack-compatible validation coverage")
    for key in ("AUC","DP20","mean_iou"):
        if not math.isfinite(cm[key]) or not 0<=cm[key]<=1:
            raise ValueError("invalid OSTrack-compatible "+key)
    for s in rows:
        prediction=directory/"predictions"/s["prediction_file"]
        if not prediction.is_file():raise FileNotFoundError(s["id"])
        if ident["variant"]=="KPF4":
            raw=np.loadtxt(prediction,delimiter=",",ndmin=2)
            standard=np.loadtxt(directory/s["standard_result"],delimiter=",",ndmin=2)
            seconds=np.loadtxt(directory/s["time_file"],ndmin=1)
            frame_rows=list(csv.DictReader((directory/"frame_metrics"/s["frame_metrics_file"]).open()))
            expected_ids=[path.stem for seq in seqs if seq["id"]==s["id"] for path in seq["paths"]]
            if (raw.shape!=standard.shape or raw.shape!=(s["frames_total"],4) or
                len(seconds)!=len(raw) or len(frame_rows)!=len(raw) or
                s.get("frame_ids")!=expected_ids or
                [row.get("frame_id") for row in frame_rows]!=expected_ids or
                not np.isfinite(raw).all() or not np.isfinite(standard).all() or
                (standard[:,2:]<=0).any() or not np.isfinite(seconds).all() or (seconds<=0).any() or
                not np.allclose(raw,standard,atol=1e-5,rtol=0)):
                raise ValueError(f"KPF4 result export integrity failed: {s['id']}")
    for f in ("sequence_metrics.csv","curves.csv"):
        if not (directory/f).is_file():raise FileNotFoundError(f)
    if ident["variant"]=="KPF4":
        for f in ("protocol.json","domain_metrics.csv","result_plots/success_plot.pdf",
                  "result_plots/success_plot.png","result_plots/precision_plot.pdf",
                  "result_plots/precision_plot.png"):
            if not (directory/f).is_file():raise FileNotFoundError(f)
    mode=p["model_config"]["mode"]
    if mode in ("diffusion","refine") and r["timing"]["diffusion_nfe" if mode=="diffusion" else "refinement_nfe"]!=ident["requested_nfe"]:
        raise ValueError("NFE mismatch")
    return r

def summarize(out,records):
    tmp=out/"epochs.csv.tmp"
    with tmp.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=["epoch","AUC","DP20","mean_iou","ostrack_hot2023_AUC","ostrack_hot2023_DP20","sequences_scored","sequences_skipped","frames_scored","FPS","checkpoint_sha256","variant","seed","split","synthetic","NFE"])
        w.writeheader();w.writerows(records)
    tmp.replace(out/"epochs.csv")

def monitor(a):
    verify_protocol(a.manifest)
    seqs=load_manifest(a.manifest,"validation")
    out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=True)
    status=Path(a.train_status).resolve()
    if a.epochs<1 or a.poll_seconds<=0 or a.nfe<1:raise ValueError("invalid epochs/poll/NFE")
    with (out/".watch.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        json_write(out/"watch_status.json",{"state":"running","target_epochs":a.epochs})
        try:
            records=[]
            for epoch in range(1,a.epochs+1):
                ckpt=Path(a.checkpoints).resolve()/f"epoch_{epoch:03}.pt"
                dest=out/f"epoch_{epoch:03}"
                wait_start=time.monotonic()
                while not ckpt.is_file():
                    if status.exists():
                        tr=read_json(status)
                        if tr.get("state") in ("succeeded","failed","interrupted") and not ckpt.is_file():raise RuntimeError(f"training ended before {ckpt.name}: {tr}")
                    if a.wait_timeout and time.monotonic()-wait_start>a.wait_timeout:raise TimeoutError(ckpt)
                    time.sleep(a.poll_seconds)
                ident=identity(a,ckpt,epoch)
                if dest.exists():
                    if read_json(dest/".complete.json")!=ident:raise ValueError(f"existing evaluation identity mismatch: {dest}")
                    r=validate_artifacts(dest,ident,seqs)
                    print(f"SKIP verified epoch {epoch}",flush=True)
                else:
                    # Failure leaves diagnostic directory, never a completed result.
                    tmp=Path(tempfile.mkdtemp(prefix=f".epoch_{epoch:03}.partial-",dir=out))
                    cmd=[sys.executable,"-m","tracking.test","--manifest",str(Path(a.manifest).resolve()),
                         "--checkpoint",str(ckpt),"--out",str(tmp),"--split","validation",
                         "--device",a.device,"--seed",str(a.seed),"--nfe",str(a.nfe),"--cpu-threads",str(a.cpu_threads)]
                    print(f"START epoch {epoch}: {ckpt}",flush=True)
                    with (tmp/"eval.log").open("w") as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
                    if ident!=identity(a,ckpt,epoch):raise ValueError("checkpoint or manifest changed during evaluation")
                    r=validate_artifacts(tmp,ident,seqs)
                    json_write(tmp/".complete.json",ident);tmp.rename(dest)
                    print(f"DONE epoch {epoch}: {dest}",flush=True)
                m=r["metrics"];official=r["ostrack_hot2023_compatible"]["metrics"]
                records.append(dict(epoch=epoch,AUC=m["AUC"],DP20=m["DP20"],mean_iou=m["mean_iou"],
                                    ostrack_hot2023_AUC=official["AUC"],ostrack_hot2023_DP20=official["DP20"],
                                    sequences_scored=len(r["sequences"]),sequences_skipped=len(r["skipped"]),
                                    frames_scored=m["frames"],FPS=(r["timing"]["end_to_end"] or {}).get("fps"),
                                    checkpoint_sha256=ident["checkpoint_sha256"],variant=a.variant,seed=a.seed,split="validation",synthetic=bool(r["protocol"]["synthetic_train"] or r["protocol"]["synthetic_eval"]),NFE=r["timing"]["diffusion_nfe"] or r["timing"]["refinement_nfe"] or 1))
                summarize(out,records)
                if a.variant=="KPF4":
                    from torch.utils.tensorboard import SummaryWriter
                    with SummaryWriter(str(out.parent/"tensorboard"/"eval")) as writer:
                        for key in ("AUC","DP20","mean_iou","OP50","OP75"):
                            if key in m: writer.add_scalar("eval/epoch/"+key,m[key],epoch)
            json_write(out/"watch_status.json",{"state":"succeeded","evaluated_epochs":a.epochs})
        except BaseException as e:
            json_write(out/"watch_status.json",{"state":"failed","error":str(e)})
            raise

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("manifest","checkpoints","out","train-status","variant","device"):p.add_argument("--"+k,required=True)
    p.add_argument("--epochs",type=int,required=True);p.add_argument("--seed",type=int,default=0)
    p.add_argument("--nfe",type=int,required=True);p.add_argument("--cpu-threads",type=int,default=2)
    p.add_argument("--poll-seconds",type=float,default=5);p.add_argument("--wait-timeout",type=float,default=0)
    return p
if __name__=="__main__":
    a=parser().parse_args()
    monitor(a)
