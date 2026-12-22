"""Manifest loading and split isolation audit."""
import hashlib, json, re
from pathlib import Path
import numpy as np
from PIL import Image

def natural_key(p):
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", str(p))]

def load_manifest(path, split=None):
    path = Path(path).resolve()
    raw = json.loads(path.read_text())
    root = (path.parent / raw.get("root", ".")).resolve()
    out = []
    ids = set()
    for seq in raw["sequences"]:
        name = seq["id"]
        if name in ids: raise ValueError(f"duplicate sequence: {name}")
        ids.add(name)
        if split is not None and seq["split"] != split: continue
        s = dict(seq)
        if "frames" in s:
            frames = [(root / x).resolve() for x in s["frames"]]
        else:
            frames = sorted(root.glob(s["frames_glob"]), key=natural_key)
        if not frames: raise ValueError(f"{name}: no frames")
        if any(not x.is_file() for x in frames): raise FileNotFoundError(name)
        if len(set(frames)) != len(frames): raise ValueError(f"{name}: repeated path")
        if "fc_root" in s or s.get("paired_fc_required"):
            if "fc_root" not in s:
                raise ValueError(f"{name}: paired FC requires fc_root")
            fc_dir=(root / s["fc_root"]).resolve()
            if not fc_dir.is_dir() or not fc_dir.is_relative_to(root):
                raise ValueError(f"{name}: invalid FalseColor directory")
            fc_candidates=list(fc_dir.glob("*.jpg"))
            by_stem={p.stem:p.resolve() for p in fc_candidates}
            if len(by_stem)!=len(fc_candidates) or {p.stem for p in frames}!=set(by_stem):
                raise ValueError(f"{name}: raw/FalseColor frame IDs differ")
            s["fc_paths"]=[by_stem[p.stem] for p in frames]
        g = root / s["gt"]
        gt = np.array([[float(z) for z in re.split(r"[,;\s]+", line.strip()) if z]
                       for line in g.read_text().splitlines() if line.strip()], np.float32)
        if gt.shape != (len(frames),4) or not np.isfinite(gt).all():
            raise ValueError(f"{name}: GT must be frame-aligned finite xywh")
        if s.get("box_format","xywh") != "xywh": raise ValueError("only xywh accepted")
        if not s.get("value_scale",0)>0: raise ValueError(f"{name}: specify positive value_scale")
        if "layout" not in s: raise ValueError(f"{name}: explicit layout required")
        s["paths"],s["boxes"] = frames,gt
        s["valid"] = (gt[:,2:] > 0).all(1)
        if "absence" in s:
            flags=np.loadtxt(root/s["absence"],dtype=int,ndmin=1)
            if flags.shape != (len(frames),): raise ValueError(f"{name}: bad absence flags")
            s["valid"] &= flags == 0
        if not s["valid"].any(): raise ValueError(f"{name}: no valid target frame")
        if s["split"] != "train" and not s["valid"][0]:
            raise ValueError(f"{name}: first frame absent")
        out.append(s)
    if not out: raise ValueError(f"no sequences for split {split!r}")
    return out

def confirmed_shared_frame_pairs(raw, seqs):
    """Validate exact cross-split shared frames with different tracked targets."""
    entries=raw.get("confirmed_shared_frames",[])
    if not isinstance(entries,list):raise ValueError("confirmed_shared_frames must be a list")
    by_id={s["id"]:s for s in seqs}; allowed=set()
    for e in entries:
        if set(e)!={"train_id","validation_id","train_first","validation_first","count"}:
            raise ValueError("invalid confirmed_shared_frames entry")
        a=by_id.get(e["train_id"]);b=by_id.get(e["validation_id"])
        if a is None or b is None or a["split"]!="train" or b["split"]!="validation":
            raise ValueError("confirmed shared frames require train and validation sequences")
        if not isinstance(e["count"],int) or e["count"]<1:
            raise ValueError("confirmed shared frame count must be positive")
        try:
            ai=next(i for i,p in enumerate(a["paths"]) if p.name==e["train_first"])
            bi=next(i for i,p in enumerate(b["paths"]) if p.name==e["validation_first"])
        except StopIteration as exc:raise ValueError("confirmed shared frame start missing") from exc
        if ai+e["count"]>len(a["paths"]) or bi+e["count"]>len(b["paths"]):
            raise ValueError("confirmed shared frame range exceeds sequence")
        for k in range(e["count"]):
            pa,pb=a["paths"][ai+k],b["paths"][bi+k]
            if pa.suffix.lower()==pb.suffix.lower()==".npy":
                same_pixels=np.array_equal(np.load(pa),np.load(pb))
            else:
                with Image.open(pa) as image_a, Image.open(pb) as image_b:
                    same_pixels=np.array_equal(np.asarray(image_a),np.asarray(image_b))
            if not same_pixels:
                raise ValueError(f"confirmed shared frame pixels differ: {pa}, {pb}")
            if np.array_equal(a["boxes"][ai+k],b["boxes"][bi+k]):
                raise ValueError(f"confirmed shared frame has identical target GT: {pa}, {pb}")
            pair=((a["split"],a["id"],str(pa)),(b["split"],b["id"],str(pb)))
            if pair in allowed:raise ValueError("duplicate confirmed shared frame pair")
            allowed.add(pair)
    return allowed

def audit(manifest,hash_mode=False):
    seqs=load_manifest(manifest)
    raw=json.loads(Path(manifest).read_text())
    confirmed_list=raw.get("confirmed_distinct_groups",[])
    if not isinstance(confirmed_list,list) or len(confirmed_list)!=len(set(confirmed_list)):
        raise ValueError("confirmed_distinct_groups must be a unique list")
    confirmed=set(confirmed_list); seen_confirmed=set()
    allowed=confirmed_shared_frame_pairs(raw,seqs)
    known={}; collisions=[]; groups={};seen_allowed=set()
    for s in seqs:
        group=s.get("group_id",s["id"])
        old_group=groups.get(group)
        if old_group is not None and old_group[0]!=s["split"]:
            if group in confirmed:seen_confirmed.add(group)
            else:collisions.append([old_group,[s["split"],s["id"],"group:"+group]])
        groups[group]=[s["split"],s["id"],"group:"+group]
        for p in s["paths"]:
            key=hashlib.sha256(p.read_bytes()).hexdigest() if hash_mode else str(p)
            old=known.get(key)
            if old is not None and old[0]!=s["split"]:
                pair=(tuple(old),(s["split"],s["id"],str(p)))
                if pair in allowed:seen_allowed.add(pair)
                else:collisions.append([old,list(pair[1])])
            else: known[key]=[s["split"],s["id"],str(p)]
    if confirmed!=seen_confirmed:
        raise ValueError(f"unused confirmed distinct groups: {sorted(confirmed-seen_confirmed)}")
    return {"sequences":len(seqs),"frames":sum(len(s["paths"]) for s in seqs),"cross_split_collisions":collisions,"confirmed_distinct_groups":sorted(seen_confirmed),"confirmed_shared_frame_pairs":len(allowed),"hash_mode":hash_mode}
