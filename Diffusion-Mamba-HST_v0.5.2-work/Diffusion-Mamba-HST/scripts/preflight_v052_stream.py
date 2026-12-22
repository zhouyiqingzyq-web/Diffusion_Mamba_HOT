"""Run actual paired online tracking on consecutive validation frames, without scoring."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from lib.config import load
from lib.data import load_manifest, decode_paired
from lib.models import make_model
from lib.test.tracker.dmhst import OnlineTracker
from lib.utils.runtime import json_write, manifest_digest, source_digest
from lib.config import ROOT


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",required=True)
    parser.add_argument("--config",required=True)
    parser.add_argument("--prior-weights",required=True)
    parser.add_argument("--out",required=True)
    parser.add_argument("--device",default="cuda:0")
    args=parser.parse_args()
    device=torch.device(args.device)
    cfg=load(args.config,"KPF4")
    model=make_model(cfg,prior_path=args.prior_weights).to(device).eval()
    rows=[]
    sequences=load_manifest(args.manifest,"validation")
    for domain in ("RedNIR","VIS","NIR"):
        sequence=next(s for s in sequences if s["domain"]==domain and len(s["paths"])>=3)
        tracker=OnlineTracker(model,cfg["data"],device,nfe=4,seed=0)
        first=tracker.initialize_paired(decode_paired(sequence,0),sequence["boxes"][0])
        predictions=[first.tolist()]
        calls=[]
        for index in (1,2):
            pred,wall_ms,model_ms,n=tracker.track_paired(decode_paired(sequence,index))
            if not np.isfinite(pred).all() or n!=4:
                raise ValueError(f"{domain} stream invalid at frame {index}")
            predictions.append(pred.tolist())
            calls.append(n)
        rows.append({"domain":domain,"native_bands":len(tracker.zm),"sequence":sequence["id"],
                     "frame_ids":[p.stem for p in sequence["paths"][:3]],
                     "predictions":predictions,"decoder_calls":calls})
        print(json.dumps(rows[-1]),flush=True)
    json_write(args.out,{"diagnostic_only":True,"manifest_sha256":manifest_digest(args.manifest),
                         "source_sha256":source_digest(ROOT),"rows":rows})


if __name__=="__main__":
    main()
