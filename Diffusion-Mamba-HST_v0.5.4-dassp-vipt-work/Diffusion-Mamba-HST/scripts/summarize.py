"""Summarize completed DEV or explicitly predeclared validation epochs, paired factorial interaction and bootstrap CIs.
Never automatically select or evaluate test data."""
import argparse,json,csv,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--runs",required=True);p.add_argument("--out",required=True);p.add_argument("--bootstrap",type=int,default=2000);p.add_argument("--validation-epoch",type=int,help="explicit epoch, not best selection");p.add_argument("--run-id",help="select a single run directory when --runs contains multiple runs");a=p.parse_args()
    root=Path(a.runs); groups=defaultdict(list); lookup={}; profiles={}; records=[]
    if a.validation_epoch is None:
        files=sorted(root.glob("**/dev_nfe_*/metrics.json"));split="dev"
    else:
        files=sorted(root.glob(f"**/evaluation/epoch_{a.validation_epoch:03}/metrics.json"))+sorted(root.glob("**/validation_nfe_*/metrics.json"));split="validation"
    for file in files:
        j=json.loads(file.read_text()); pr=j["protocol"]; t=j["timing"]
        run=file.parent.parent.parent if file.parent.parent.name=="evaluation" else file.parent.parent
        run_id=run.name
        if a.run_id and run_id!=a.run_id:continue
        if pr["split"]!=split or pr.get("debug_max_batches"): continue
        if split=="validation":
            if pr["checkpoint_epoch"]!=a.validation_epoch:continue
            if file.parent.parent.name=="evaluation" and not (file.parent/".complete.json").exists():raise ValueError("incomplete evaluation")
        variant=pr["variant"];seed=pr["train_seed"];n=t["diffusion_nfe"] or t.get("refinement_nfe",0)
        key=(variant,n,seed)
        if key in lookup:raise ValueError(f"duplicate result {key}; select one run with --run-id")
        lookup[key]=j
        j["_run_id"]=run_id
        j["_config_sha256"]=hashlib.sha256(json.dumps({k:pr.get(k) for k in ("model_config","data_config","train_config")},sort_keys=True).encode()).hexdigest()
        prof=run/f"profile_nfe_{n if n else 1}.json"
        if prof.exists(): profiles[key]=json.loads(prof.read_text())
        groups[variant,n].append(j)
    if not groups: raise ValueError("no non-debug results for requested protocol/epoch")
    digests={x["protocol"]["manifest_sha256"] for x in lookup.values()}
    init={x["protocol"]["include_init"] for x in lookup.values()}
    if len(digests)!=1 or len(init)!=1:raise ValueError("incompatible evaluation protocols")
    seq_sets={tuple(sorted(q["id"] for q in x["sequences"])) for x in lookup.values()}
    if len(seq_sets)!=1:raise ValueError("incompatible evaluated sequence sets")
    for (v,n), js in sorted(groups.items()):
        if len({j["_config_sha256"] for j in js})!=1:
            raise ValueError(f"{v} NFE={n}: configuration differs; select one run with --run-id")
        r={"run_ids":";".join(sorted(j["_run_id"] for j in js)),"config_sha256":js[0]["_config_sha256"],"variant":v,"nfe":n,"mode":js[0]["protocol"]["model_config"]["mode"],"seeds":len(js),"synthetic":any(x["protocol"].get("synthetic_eval") or x["protocol"].get("synthetic_train") for x in js)}
        for k in ("AUC","DP20","mean_iou"):
            vs=[x["metrics"][k] for x in js];r[k+"_mean"]=float(np.mean(vs));r[k+"_std"]=float(np.std(vs,ddof=1)) if len(vs)>1 else None
        fs=[x["timing"]["end_to_end"]["fps"] for x in js if x["timing"]["end_to_end"]]
        r["fps_mean"]=float(np.mean(fs)) if fs else None
        ps=[x["timing"]["end_to_end"]["p95_ms"] for x in js if x["timing"]["end_to_end"]]
        r["p95_ms_mean"]=float(np.mean(ps)) if ps else None
        mem=[x["timing"]["cuda_peak_allocated_mib"] for x in js if x["timing"]["cuda_peak_allocated_mib"] is not None]
        r["cuda_peak_mib_max"]=max(mem) if mem else None
        pp=[profiles[v,n,j["protocol"]["train_seed"]] for j in js if (v,n,j["protocol"]["train_seed"]) in profiles]
        counts={q["params_total"] for q in pp}
        if len(counts)>1: raise ValueError("parameter counts differ across seeds")
        r["params_total"]=next(iter(counts)) if counts else None
        r["params_trainable"]=pp[0]["params_trainable"] if pp else None
        r["visual_cache_bytes"]=pp[0].get("visual_cache_bytes") if pp else None
        r["template_cache_bytes"]=pp[0].get("template_cache_bytes") if pp else None
        flop=[q["partial_profiler_flops"] for q in pp if q["partial_profiler_flops"] is not None]
        r["partial_profiler_flops_mean"]=float(np.mean(flop)) if flop else None
        records.append(r)
    interactions=[];rng=np.random.default_rng(1234)
    for family in ("A","H","K","KT","KP"):
        for n in sorted({n for v,n,s in lookup if v==family+"3"}):
            vals=[]; seeds=[]
            for s in sorted({s for v,nn,s in lookup}):
                keys=[(family+"0",0,s),(family+"1",0,s),(family+"2",n,s),(family+"3",n,s)]
                if not all(k in lookup for k in keys):continue
                js=[lookup[k] for k in keys]
                models=[{k:v for k,v in j["protocol"]["model_config"].items() if k not in ("mixer","mode")} for j in js]
                if any(m!=models[0] for m in models): raise ValueError(f"{family}0-{family}3 model configs differ beyond mixer/mode")
                for field in ("data_config","train_config"):
                    if any(j["protocol"].get(field)!=js[0]["protocol"].get(field) for j in js):raise ValueError(f"factorial {field} mismatch")
                seq=[{q["id"]:q["AUC"] for q in j["sequences"]} for j in js]
                if not all(set(x)==set(seq[0]) for x in seq):raise ValueError("paired sequences differ")
                if any(j["protocol"]["env"]["device"]!=js[0]["protocol"]["env"]["device"] or j["protocol"]["env"]["gpu"]!=js[0]["protocol"]["env"]["gpu"] for j in js):raise ValueError("device mismatch")
                vals.append([seq[3][i]-seq[1][i]-seq[2][i]+seq[0][i] for i in sorted(seq[0])]);seeds.append(s)
            if vals:
                v=np.asarray(vals); boot=[]
                for _ in range(a.bootstrap):
                    si=rng.integers(0,len(v),len(v)); qi=rng.integers(0,v.shape[1],v.shape[1]);boot.append(float(v[si][:,qi].mean()))
                interactions.append({"family":family,"nfe":n,"paired_seeds":seeds,"synthetic":any(x["protocol"].get("synthetic_eval") or x["protocol"].get("synthetic_train") for x in lookup.values()),"AUC_interaction":float(v.mean()),"bootstrap_95_CI":np.percentile(boot,[2.5,97.5]).tolist(),"warning":"With <3 seeds, CI is exploratory; resamples seeds and sequence IDs."})
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    with (out/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    (out/"interaction.json").write_text(json.dumps(interactions,indent=2));print(json.dumps({"runs":len(lookup),"interaction":interactions},indent=2))
if __name__=="__main__":main()
