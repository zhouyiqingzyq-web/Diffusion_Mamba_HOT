"""Train localization latent codec on training crops only; freeze in downstream models."""
import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from lib.train.data import PairDataset
from lib.data import audit
from lib.config import load
from lib.models import BoxCodec
from lib.utils.runtime import *
def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--manifest",required=True); p.add_argument("--config"); p.add_argument("--out",required=True); p.add_argument("--epochs",type=int,default=10); p.add_argument("--seed",type=int,default=0); p.add_argument("--device",default="auto"); p.add_argument("--max-batches",type=int,default=0); a=p.parse_args()
    if audit(a.manifest)["cross_split_collisions"]: raise ValueError("cross-split collision")
    seed_all(a.seed); torch.set_num_threads(2); c=load(a.config); d=select_device(a.device)
    ds=PairDataset(a.manifest,"train",c["data"]); dl=DataLoader(ds,batch_size=c["train"]["batch_size"],shuffle=True,num_workers=0)
    codec=BoxCodec(c["model"]["candidates"],c["model"]["latent_dim"]).to(d)
    opt=torch.optim.AdamW(codec.parameters(),lr=1e-3)
    for ep in range(a.epochs):
        total=0.; seen=0
        for i,b in enumerate(dl):
            y=b["target"][b["visible"]].to(d)
            if len(y):
                loss=(codec.decode(codec.encode(y))-y).abs().mean()
                opt.zero_grad(); loss.backward(); opt.step(); total+=float(loss)*len(y); seen+=len(y)
            if a.max_batches and i+1>=a.max_batches: break
        print("codec epoch",ep+1,"train L1",total/max(seen,1),"valid",seen,flush=True)
        if not seen: raise RuntimeError("no visible boxes")
    path=Path(a.out); path.parent.mkdir(parents=True,exist_ok=True)
    atomic_save({"codec":codec.state_dict(),"manifest_sha256":manifest_digest(a.manifest),"seed":a.seed,"epochs":a.epochs,"debug_max_batches":a.max_batches},path)
if __name__=="__main__": main()
