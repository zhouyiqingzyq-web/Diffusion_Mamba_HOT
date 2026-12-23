"""Plan every official terminal anchor and homogeneous microbatch without pixels."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from lib.config import load
from lib.train.data.kpf4_dataset import KPF4ClipDataset
from lib.train.data.kpf4_sampler import DomainBatchSampler
from lib.utils.runtime import json_write, manifest_digest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",required=True)
    parser.add_argument("--config",required=True)
    parser.add_argument("--out",required=True)
    parser.add_argument("--seed",type=int,default=0)
    args=parser.parse_args()
    cfg=load(args.config,"KPF4")
    dataset=KPF4ClipDataset(args.manifest,"train",cfg["data"])
    sampler=DomainBatchSampler(dataset,cfg["train"]["batch_size"],args.seed+1)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    counts=Counter();batch_counts=Counter();tail=Counter();seen=set()
    with (out/"domain_batch_coverage.csv").open("w",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["epoch","batch_index","domain","native_bands","clips","sample_ids"])
        for batch_index,ids in enumerate(sampler,1):
            domains={dataset.seqs[dataset.pairs[i][0]]["domain"] for i in ids}
            if len(domains)!=1 or seen.intersection(ids):
                raise ValueError("mixed domain or repeated anchor in batch plan")
            domain=domains.pop()
            native={"RedNIR":15,"VIS":16,"NIR":25}[domain]
            seen.update(ids);counts[domain]+=len(ids);batch_counts[domain]+=1
            if len(ids)<cfg["train"]["batch_size"]:tail[domain]+=1
            writer.writerow([1,batch_index,domain,native,len(ids),json.dumps(ids)])
    if seen!=set(range(len(dataset))):
        raise ValueError("incomplete anchor plan")
    report={"manifest_sha256":manifest_digest(args.manifest),"seed":args.seed,
            "eligible_anchors":len(dataset),"planned_unique_anchors":len(seen),
            "physical_batch_size":cfg["train"]["batch_size"],
            "microbatches":len(sampler),"by_domain":dict(counts),
            "microbatches_by_domain":dict(batch_counts),"tail_batches_by_domain":dict(tail),
            "scope":"index_plan_only; actual loader/forward/optimizer ledger is separate"}
    json_write(out/"anchor_plan.json",report)
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
