"""Official full-data training plus independent per-epoch evaluation supervisor (Linux)."""
import argparse,fcntl,json,os,signal,subprocess,sys,time
from pathlib import Path
import torch
from lib.config import load
from lib.data.protocol import verify_protocol
from lib.utils.runtime import json_write
from scripts.watch_epochs import sha256

def execute(cmd,log):
    print("RUN",cmd,flush=True)
    with log.open("a") as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)

def stop_child(p):
    if p.poll() is None:
        try:os.killpg(p.pid,signal.SIGTERM)
        except ProcessLookupError:pass
        try:p.wait(timeout=15)
        except subprocess.TimeoutExpired:
            try:os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            p.wait()

def interrupt(signum,frame):
    raise KeyboardInterrupt(f"signal {signum}")

def run(a):
    if min(a.epochs,a.batch_size,a.nfe,a.cpu_threads)<1 or a.workers<0:raise ValueError("invalid numeric arguments")
    manifest=Path(a.manifest).resolve();out=Path(a.out).resolve()
    synthetic=bool(json.loads(manifest.read_text()).get("synthetic",False))
    if synthetic!=a.synthetic:raise ValueError("synthetic data requires explicit --synthetic; real data must not use it")
    for device in (a.train_device,a.eval_device):
        d=torch.device(device)
        if d.type=="cuda" and (d.index is None or not torch.cuda.is_available() or d.index>=torch.cuda.device_count()):
            raise RuntimeError(f"explicit available CUDA index required: {device}")
        if not synthetic and (d.type!="cuda" or a.backend!="native"):
            raise RuntimeError("real official run requires native CUDA Mamba; no silent CPU fallback")
    if a.train_device==a.eval_device and a.train_device.startswith("cuda") and not a.allow_same_device:
        raise ValueError("separate GPUs preferred; --allow-same-device requires verified concurrent memory headroom")
    cfg=load(a.config,a.variant,{"model.ssm_backend":a.backend,"train.batch_size":a.batch_size,"train.workers":a.workers,"train.epochs":a.epochs,"train.save_every":1})
    if cfg["train"].get("sampling","uniform")!="uniform":raise ValueError("full coverage requires uniform sampler")
    if not 1<=a.nfe<=cfg["model"]["diff_steps"]:raise ValueError("invalid NFE")
    report=verify_protocol(manifest,cfg["data"])
    kpf4=cfg["model"].get("backbone_kind")=="kpf4_dssab"
    if kpf4 and not a.pair_audit_dir:
        raise ValueError("KPF4 requires completed --pair-audit-dir")
    out.mkdir(parents=True,exist_ok=True)
    with (out/".supervisor.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        checkpoints=out/"checkpoints";checkpoints.mkdir(exist_ok=True)
        if not a.resume and (list(checkpoints.glob("*.pt")) or (out/"evaluation"/"epochs.csv").exists()):
            raise FileExistsError("existing run; explicit --resume or new output")
        if a.resume:
            resume=Path(a.resume).resolve()
            ck=torch.load(resume,map_location="cpu",weights_only=True)
            epoch=int(ck["epoch"])
            if resume!=checkpoints/f"epoch_{epoch:03}.pt":raise ValueError("resume from latest immutable epoch checkpoint in same run")
            if epoch>a.epochs or any(not (checkpoints/f"epoch_{i:03}.pt").is_file() for i in range(1,epoch+1)) or {p.name for p in checkpoints.glob("epoch_*.pt")}!={f"epoch_{i:03}.pt" for i in range(1,epoch+1)}:
                raise ValueError("resume requires complete contiguous checkpoint prefix and latest epoch")
        json_write(out/"supervisor_status.json",{"state":"preflight","target_epochs":a.epochs,"synthetic":synthetic})
        json_write(out/"coverage.json",report)
        try:
            # Full raw/decoded audit, not a subsample. Fail closed for unresolved cross-split duplication.
            base=[sys.executable,"-m"]
            if kpf4:
                execute(base+["scripts.verify_v052_ledger","--manifest",str(manifest),
                              "--audit-dir",str(Path(a.pair_audit_dir).resolve())],out/"audit.log")
            else:
                execute(base+["scripts.audit_manifest",str(manifest),"--hash","--decode","--decoded-hash","--max-bands",str(cfg["data"]["max_bands"])],out/"audit.log")
            shared=["--manifest",str(manifest),"--backend",a.backend]
            if a.config:shared+=["--config",str(Path(a.config).resolve())]
            extras=[]
            if a.codec:extras+=["--codec",str(Path(a.codec).resolve())]
            if a.prior_weights:extras+=["--prior-weights",str(Path(a.prior_weights).resolve())]
            # Check both actual devices, both forward/backward and streaming inference.
            for name,device in (("train",a.train_device),("eval",a.eval_device)):
                execute(base+["scripts.preflight",*shared,*extras,"--variants",a.variant,"--device",device,
                              "--batch-size",str(a.batch_size if name=="train" else 1),"--nfe",str(a.nfe),
                              "--out",str(out/f"preflight_{name}.json")],out/f"preflight_{name}.log")
        except BaseException as e:
            json_write(out/"supervisor_status.json",{"state":"failed","phase":"preflight","error":str(e),"target_epochs":a.epochs,"synthetic":synthetic})
            raise
        train=base+["tracking.train",*shared,*extras,"--variant",a.variant,"--seed",str(a.seed),
                    "--out",str(checkpoints),"--device",a.train_device,"--epochs",str(a.epochs),
                    "--batch-size",str(a.batch_size),"--workers",str(a.workers),"--save-every","1","--cpu-threads",str(a.cpu_threads)]
        if kpf4:train.extend(["--pair-audit-dir",str(Path(a.pair_audit_dir).resolve())])
        if a.resume:train+=["--resume",str(resume)]
        status=out/"train_status.json"
        watch=base+["scripts.watch_epochs","--manifest",str(manifest),"--checkpoints",str(checkpoints),
                    "--out",str(out/"evaluation"),"--train-status",str(status),"--variant",a.variant,
                    "--device",a.eval_device,"--epochs",str(a.epochs),"--seed",str(a.seed),"--nfe",str(a.nfe),
                    "--poll-seconds",str(a.poll_seconds),"--cpu-threads",str(a.cpu_threads)]
        meta={"manifest_sha256":sha256(manifest),"target_epochs":a.epochs,"synthetic":synthetic}
        json_write(status,{**meta,"state":"running"})
        processes=[]
        try:
            with (out/"train.log").open("a") as trlog,(out/"watch.log").open("a") as evlog:
                tr=subprocess.Popen(train,stdout=trlog,stderr=subprocess.STDOUT,start_new_session=True);processes.append(tr)
                ev=subprocess.Popen(watch,stdout=evlog,stderr=subprocess.STDOUT,start_new_session=True);processes.append(ev)
                json_write(out/"processes.json",{**meta,"supervisor_pid":os.getpid(),"train_pid":tr.pid,"watch_pid":ev.pid,"train_command":train,"watch_command":watch})
                json_write(out/"supervisor_status.json",{**meta,"state":"running","supervisor_pid":os.getpid(),"train_pid":tr.pid,"watch_pid":ev.pid})
                print(f"train PID={tr.pid}, watcher PID={ev.pid}",flush=True)
                while tr.poll() is None:
                    if ev.poll() not in (None,0):
                        # Only terminate this supervisor's own child, never other users' jobs.
                        stop_child(tr);break
                    time.sleep(0.25)
                rc=tr.wait()
                json_write(status,{**meta,"state":"succeeded" if rc==0 else "failed","returncode":rc})
                erc=ev.wait()
                json_write(out/"supervisor_status.json",{**meta,"state":"succeeded" if rc==erc==0 else "failed","train_returncode":rc,"watch_returncode":erc})
                if rc or erc:raise RuntimeError(f"train={rc}, watcher={erc}; inspect logs")
        except BaseException:
            for p in processes: stop_child(p)
            if read_status(status)=="running":json_write(status,{**meta,"state":"interrupted"})
            raise

def read_status(path):return json.loads(path.read_text()).get("state")

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("manifest","out","train-device","eval-device"):p.add_argument("--"+k,required=True)
    p.add_argument("--variant",default="KP3");p.add_argument("--config");p.add_argument("--epochs",type=int,required=True)
    p.add_argument("--batch-size",type=int,default=4);p.add_argument("--workers",type=int,default=4)
    p.add_argument("--seed",type=int,default=0);p.add_argument("--nfe",type=int,default=4)
    p.add_argument("--backend",choices=["native","reference"],default="native")
    p.add_argument("--cpu-threads",type=int,default=2);p.add_argument("--poll-seconds",type=float,default=5)
    p.add_argument("--resume");p.add_argument("--codec");p.add_argument("--prior-weights")
    p.add_argument("--pair-audit-dir")
    p.add_argument("--synthetic",action="store_true");p.add_argument("--allow-same-device",action="store_true")
    return p
if __name__=="__main__":
    signal.signal(signal.SIGTERM,interrupt)
    run(parser().parse_args())
