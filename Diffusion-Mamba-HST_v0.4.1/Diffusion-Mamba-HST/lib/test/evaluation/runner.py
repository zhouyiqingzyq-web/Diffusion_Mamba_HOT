"""Held-out OPE, metrics and experiment artifacts."""
import argparse,csv,json,time,hashlib
from pathlib import Path
import numpy as np
import torch
from lib.data import load_manifest,audit
from lib.test.tracker import load_tracker,track_sequence
from .metrics import scores,aggregate,ostrack_hot_scores
from lib.utils.runtime import seed_all,select_device,manifest_digest,env_info,json_write

def run(a):
    torch.set_num_threads(a.cpu_threads); device=select_device(a.device); seed_all(a.seed)
    model,c,ck=load_tracker(a.checkpoint,device)
    if a.split is None:
        a.split="validation" if json.loads(Path(a.manifest).read_text()).get("protocol")=="training_validation" else "dev"
    if a.split=="train": raise ValueError("use a held-out split for evaluation")
    if a.split=="test" and not a.allow_test: raise ValueError("test split is sealed: pass --allow-test only after selection")
    if manifest_digest(a.manifest)!=ck["manifest_sha256"] and not a.allow_external: raise ValueError("different manifest; explicit --allow-external for cross-domain experiment")
    if audit(a.manifest)["cross_split_collisions"]: raise ValueError("cross-split path collision")
    nfe=a.nfe if a.nfe is not None else c["eval"]["nfe"]
    if not 1<=nfe<=c["model"]["diff_steps"]: raise ValueError("invalid nfe")
    if c["model"]["mode"] not in ("diffusion","refine"): nfe=1
    seqs=load_manifest(a.manifest,a.split)
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    pred_dir=out/"predictions"; pred_dir.mkdir(exist_ok=True)
    rows=[]; official_rows=[]; times=[]; forwards=[]; calls=[]; mem=[]; skipped=[]
    include_init=a.include_init or c["eval"]["include_init"]
    for j,s in enumerate(seqs):
        # Stable per-sequence random seed, independent of eval ordering.
        sid=int.from_bytes(hashlib.sha256(s["id"].encode()).digest()[:4],"little")
        pred,wall,forward,nc,m=track_sequence(model,s,c["data"],device,nfe,a.seed+sid,c["eval"]["warmup"])
        np.savetxt(pred_dir/f"{j:04d}.csv",pred,delimiter=",",fmt="%.6f")
        valid=s["valid"].copy()
        if not include_init: valid[0]=False
        times+=wall; forwards+=forward; calls+=nc
        if m is not None: mem.append(m)
        meta={"id":s["id"],"domain":s.get("domain","unknown"),"prediction_file":f"{j:04d}.csv","frames_total":len(pred)}
        official=ostrack_hot_scores(pred,s["boxes"]);official.update(meta);official_rows.append(official)
        if not valid.any(): skipped.append(meta); continue
        r=scores(pred,s["boxes"],valid); r.update(meta); rows.append(r)
    agg=aggregate(rows)
    official_agg=aggregate(official_rows)
    def timing(x): return {"mean_ms":float(np.mean(x)),"p95_ms":float(np.percentile(x,95)),"fps":1000/float(np.mean(x))} if x else None
    domains={d:aggregate([r for r in rows if r["domain"]==d]) for d in sorted({r["domain"] for r in rows})}
    result={"metrics":agg,"ostrack_hot2023_compatible":{"metrics":official_agg,"sequences":official_rows},"domains":domains,"sequences":rows,"skipped":skipped,"timing":{"end_to_end":timing(times),"model_only":timing(forwards),"cuda_peak_allocated_mib":max(mem) if mem else None,"decoder_calls_per_tracked_frame":float(np.mean(calls)) if calls else None,"diffusion_nfe":nfe if c["model"]["mode"]=="diffusion" else 0,"refinement_nfe":nfe if c["model"]["mode"]=="refine" else 0},"protocol":{"split":a.split,"include_init":include_init,"absence_ignored":True,"aggregation":"sequence_mean, with frame_weighted secondary","success":"21 thresholds 0..1, IoU > threshold","precision":"pixel distance <= threshold","ostrack_hot2023_compatible":"local OSTrack/SST extract_results default: inclusive xywh, initialized first frame included, invalid GT in denominator","crop_reference":"previous prediction","seed":a.seed,"checkpoint":str(Path(a.checkpoint).resolve()),"checkpoint_epoch":ck["epoch"],"variant":ck["variant"],"train_seed":ck["seed"],"debug_max_batches":ck.get("debug_max_batches",0),"manifest_sha256":manifest_digest(a.manifest),"synthetic_eval":bool(json.loads(Path(a.manifest).read_text()).get("synthetic",False)),"synthetic_train":ck.get("synthetic_train",False),"model_config":c["model"],"data_config":c["data"],"train_config":c["train"],"prior_sha256":ck.get("prior_sha256"),"env":env_info(device)}}
    json_write(out/"metrics.json",result)
    with (out/"sequence_metrics.csv").open("w",newline="") as f:
        fields=["id","domain","AUC","DP20","mean_iou","frames","frames_total","prediction_file"]
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader();w.writerows(rows)
    with (out/"curves.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["success_threshold","success_rate","precision_threshold","precision_rate"])
        for i in range(51): w.writerow([agg["success_thresholds"][i] if i<21 else "",agg["success_curve"][i] if i<21 else "",agg["precision_thresholds"][i],agg["precision_curve"][i]])
    print(json.dumps({"metrics":{k:v for k,v in agg.items() if "curve" not in k and "threshold" not in k},"timing":result["timing"]},indent=2))
    return result
def parser():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--manifest",required=True);p.add_argument("--checkpoint",required=True);p.add_argument("--out",required=True)
    p.add_argument("--split",choices=["dev","test","validation"]);p.add_argument("--nfe",type=int);p.add_argument("--seed",type=int,default=0);p.add_argument("--device",default="auto");p.add_argument("--cpu-threads",type=int,default=2)
    p.add_argument("--allow-test",action="store_true");p.add_argument("--allow-external",action="store_true");p.add_argument("--include-init",action="store_true");return p
if __name__=="__main__": run(parser().parse_args())
