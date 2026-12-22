"""Explicit DEV-only checkpoint selection. Defaults to dry run; never opens test."""
import argparse,shlex,subprocess,sys,json
from pathlib import Path
from lib.utils.runtime import json_write
import torch

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",required=True);p.add_argument("--manifest",required=True);p.add_argument("--out",required=True)
    p.add_argument("--device",default="cuda");p.add_argument("--nfe",type=int,required=True)
    p.add_argument("--epochs",nargs="+",type=int,required=True,help="predeclare candidate epochs")
    p.add_argument("--execute",action="store_true");a=p.parse_args()
    if json.loads(Path(a.manifest).read_text()).get("protocol")=="training_validation":raise ValueError("official protocol: report all epochs; no DEV selector")
    run=Path(a.run);out=Path(a.out);rows=[]
    for ep in sorted(set(a.epochs)):
        ck=run/f"epoch_{ep:03}.pt"
        if not ck.is_file():raise FileNotFoundError(ck)
        meta=torch.load(ck,map_location="cpu",weights_only=True)
        if meta.get("debug_max_batches"):raise ValueError("debug checkpoints cannot enter selection")
        dest=out/f"epoch_{ep:03}_nfe_{a.nfe}"
        cmd=[sys.executable,"-m","tracking.test","--manifest",a.manifest,"--checkpoint",str(ck),"--out",str(dest),"--split","dev","--nfe",str(a.nfe),"--seed",str(meta["seed"]),"--device",a.device]
        print(shlex.join(cmd),flush=True)
        if a.execute:
            subprocess.run(cmd,check=True)
            j=json.loads((dest/"metrics.json").read_text())
            rows.append({"epoch":ep,"checkpoint":str(ck),"AUC":j["metrics"]["AUC"],"DP20":j["metrics"]["DP20"],"synthetic":j["protocol"]["synthetic_eval"] or j["protocol"]["synthetic_train"]})
    if a.execute:
        selected=sorted(rows,key=lambda r:(-r["AUC"],r["epoch"]))[0]
        json_write(out/"selected_dev.json",{"rule":"highest DEV AUC; earliest epoch wins ties","requested_nfe":a.nfe,"candidates":rows,"selected":selected,"no_test_access":True})
if __name__=="__main__":main()
