"""Consume every real KPF4 training clip through the production DataLoader, no model."""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

import torch

from lib.config import load
from lib.train.base_functions import build_train_loader
from lib.train.data.kpf4_dataset import KPF4ClipDataset
from lib.utils.runtime import json_write, manifest_digest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",required=True)
    parser.add_argument("--config",required=True)
    parser.add_argument("--out",required=True)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--seed",type=int,default=0)
    args=parser.parse_args()
    cfg=load(args.config,"KPF4",{"train.workers":args.workers})
    dataset=KPF4ClipDataset(args.manifest,"train",cfg["data"])
    loader=build_train_loader(dataset,None,cfg,args.seed+1,torch.device("cuda:0"))
    seen=set();domains=Counter();lengths=Counter();batches=Counter();observations=0
    spatial_padded_pixels=0; spatial_total_pixels=0; outside_center=0; geometry_invalid=0
    start=time.perf_counter()
    out=Path(args.out)
    out.parent.mkdir(parents=True,exist_ok=True)
    for batch_index,batch in enumerate(loader,1):
        ids=batch["sample_id"].tolist()
        domain_set={dataset.seqs[dataset.pairs[i][0]]["domain"] for i in ids}
        if len(domain_set)!=1 or seen.intersection(ids):
            raise ValueError(f"mixed domain or repeated anchor in loaded batch {batch_index}")
        domain=domain_set.pop()
        channels={"RedNIR":15,"VIS":16,"NIR":25}[domain]
        if (batch["x"].shape!=(len(ids),3,channels,256,256) or
            batch["xfc"].shape!=(len(ids),3,3,256,256) or
            batch["z"].shape!=(len(ids),channels,128,128) or
            batch["zfc"].shape!=(len(ids),3,128,128)):
            raise ValueError(f"batch shape mismatch {batch_index}")
        valid=batch["temporal_valid"]
        if not bool(valid[:,0].all()) or bool((valid[:,1:] & ~valid[:,:-1]).any()):
            raise ValueError(f"non-right-padded temporal mask {batch_index}")
        if not bool(batch["xm"][valid].all()) or bool(batch["xm"][~valid].any()):
            raise ValueError(f"native/temporal band mask mismatch {batch_index}")
        if not bool(batch["zm"].all()):
            raise ValueError(f"template native mask mismatch {batch_index}")
        padding=batch["spatial_padding"][valid]
        if padding.ndim!=3 or bool(padding.flatten(1).all(1).any()):
            raise ValueError(f"all-padding or malformed real search crop {batch_index}")
        spatial_padded_pixels+=int(padding.sum())
        spatial_total_pixels+=padding.numel()
        outside_center+=int((valid & ~batch["center_in_crop"]).sum())
        geometry_invalid+=int((valid & ~batch["geom_representable"]).sum())
        for row,index in enumerate(ids):
            si,anchor=dataset.pairs[index]
            n=int(valid[row].sum())
            source=batch["source_index"][row,:n].tolist()
            if source[-1]!=anchor or source!=sorted(set(source)) or batch["template_index"][row]>=source[0]:
                raise ValueError(f"causal frame identity mismatch anchor {index}")
            lengths[n]+=1
            observations+=n
        seen.update(ids);domains[domain]+=len(ids);batches[domain]+=1
        if batch_index%100==0 or batch_index==len(loader):
            json_write(out.with_name("loader_dry_sweep_progress.json"),
                       {"loaded_batches":batch_index,"expected_batches":len(loader),
                        "unique_loaded_anchors":len(seen),"expected_anchors":len(dataset),
                        "elapsed_s":time.perf_counter()-start})
            print(json.dumps({"loaded_batches":batch_index,"unique_anchors":len(seen)}),flush=True)
    if seen!=set(range(len(dataset))):
        raise ValueError("incomplete real DataLoader anchor sweep")
    report={"manifest_sha256":manifest_digest(args.manifest),"workers":args.workers,
            "expected_anchors":len(dataset),"unique_loaded_anchors":len(seen),
            "expected_batches":len(loader),"loaded_batches":sum(batches.values()),
            "loaded_by_domain":dict(domains),"batches_by_domain":dict(batches),
            "search_length_hist":dict(lengths),"real_search_observations":observations,
            "spatial_padded_pixel_fraction":spatial_padded_pixels/spatial_total_pixels,
            "all_padding_real_crops":0,"outside_crop_center_observations":outside_center,
            "geometry_invalid_observations":geometry_invalid,
            "elapsed_s":time.perf_counter()-start,
            "scope":"actual CPU production DataLoader consumption; no forward/backward or optimizer"}
    json_write(out,report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    main()
