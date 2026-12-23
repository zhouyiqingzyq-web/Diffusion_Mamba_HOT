"""Official two-split protocol: use all training and validation sequences."""
from collections import Counter
from pathlib import Path
import json
import hashlib
from .manifest import load_manifest

def verify_training_view(manifest, data_cfg=None, training_dataset=None):
    """Check the official training view without loading validation annotations."""
    path=Path(manifest).resolve()
    raw=json.loads(path.read_text())
    if raw.get("protocol") != "training_validation":
        raise ValueError("official protocol required")
    if set(raw.get("split_roots", {})) != {"train", "validation"}:
        raise ValueError("train/validation roots required")
    if {s.get("split") for s in raw["sequences"]} != {"train", "validation"}:
        raise ValueError("train/validation sequence views required")
    root=(path.parent/raw.get("root", ".")).resolve()
    for split, physical in (("train", "training"), ("validation", "validation")):
        roots=raw["split_roots"][split]
        if not roots or any((root/r).resolve().name != physical for r in roots):
            raise ValueError(f"invalid {split} physical root")
    train=training_dataset.seqs if training_dataset is not None else load_manifest(path,"train")
    physical_train=[(root/r).resolve() for r in raw["split_roots"]["train"]]
    for s in train:
        paths=[*s["paths"],(root/s["gt"]).resolve(),*s.get("fc_paths",[])]
        if any(not any(p.is_relative_to(r) for r in physical_train) for p in paths):
            raise ValueError(f"{s['id']}: training path outside physical split")
        if s.get("paired_fc_required") and len(s["fc_paths"]) != len(s["paths"]):
            raise ValueError(f"{s['id']}: paired FC contract failed")
    if data_cfg is not None:
        from lib.train.data.kpf4_dataset import KPF4ClipDataset
        ds=training_dataset if training_dataset is not None else KPF4ClipDataset(path,"train",data_cfg)
        counts=Counter(i for i,_ in ds.pairs)
        if any(not counts[i] for i in range(len(ds.seqs))):
            raise ValueError("training sequence without eligible anchor")
    return {"sequences":len(train),"frames":sum(len(s["paths"]) for s in train)}


def verify_validation_view(manifest):
    """Check the official evaluation view using paths and annotations only."""
    path=Path(manifest).resolve()
    raw=json.loads(path.read_text())
    if raw.get("protocol")!="training_validation" or set(raw.get("split_roots",{}))!={"train","validation"}:
        raise ValueError("official train/validation protocol required")
    root=(path.parent/raw.get("root",".")).resolve()
    physical=[(root/r).resolve() for r in raw["split_roots"]["validation"]]
    if not physical or any(not p.is_dir() or p.name!="validation" for p in physical):
        raise ValueError("missing physical validation root")
    seqs=load_manifest(path,"validation")
    for s in seqs:
        paths=[*s["paths"],(root/s["gt"]).resolve(),*s.get("fc_paths",[])]
        if any(not any(p.is_relative_to(r) for r in physical) for p in paths):
            raise ValueError(f"{s['id']}: validation path outside physical split")
        if s.get("paired_fc_required") and len(s.get("fc_paths",[]))!=len(s["paths"]):
            raise ValueError(f"{s['id']}: incomplete FalseColor pairs")
    return seqs

def verify_protocol(manifest, data_cfg=None):
    path=Path(manifest).resolve()
    raw=json.loads(path.read_text())
    if raw.get("protocol")!="training_validation":
        raise ValueError("official launcher requires protocol=training_validation")
    seqs=load_manifest(path)
    if {s["split"] for s in seqs}!={"train","validation"}:
        raise ValueError("exactly train and validation splits required; no dev/test")
    root=(path.parent/raw.get("root",".")).resolve()
    roots=raw.get("split_roots")
    if not isinstance(roots,dict) or set(roots)!={"train","validation"}:
        raise ValueError("declare physical split_roots for train/validation")
    if any(not isinstance(v,list) or not v for v in roots.values()):
        raise ValueError("split_roots must be nonempty lists")
    derived_roots=raw.get("derived_roots",{})
    if not isinstance(derived_roots,dict) or set(derived_roots)-set(roots):
        raise ValueError("derived_roots must map only declared splits")
    expected=set()
    report={}
    for split, names in roots.items():
        paths=[(root/n).resolve() for n in names]
        if any(not p.is_dir() for p in paths):raise ValueError("missing physical split root")
        for p in paths:
            if p.name != ("training" if split=="train" else "validation"):
                raise ValueError(f"{split}: physical root must end in training or validation: {p}")
        members=[s for s in seqs if s["split"]==split]
        gt_names={Path(s["gt"]).name for s in members}
        # Inspect every GT-bearing directory, including unknown subdomains.
        discovered_all={p.resolve() for r in paths for n in gt_names for p in r.rglob(n) if p.is_file()}
        derived=set(); derived_unpaired=[]; derived_gt_mismatch=[]
        for rel in derived_roots.get(split,[]):
            p=(root/rel).resolve()
            if (not p.is_dir() or not p.name.endswith("-FalseColor") or
                    not any(p.is_relative_to(r) for r in paths)):
                raise ValueError(f"{split}: invalid derived root {p}")
            native=p.with_name(p.name[:-len("-FalseColor")])
            if not native.is_dir():raise ValueError(f"{split}: missing native counterpart for {p}")
            for g in (x.resolve() for n in gt_names for x in p.rglob(n) if x.is_file()):
                derived.add(g)
                counterpart=native/g.relative_to(p)
                if not counterpart.is_file():derived_unpaired.append(str(g))
                elif hashlib.sha256(g.read_bytes()).digest()!=hashlib.sha256(counterpart.read_bytes()).digest():
                    derived_gt_mismatch.append(str(g))
        if derived-discovered_all:raise ValueError(f"{split}: derived root outside discovered GT set")
        discovered=discovered_all-derived
        declared={(root/s["gt"]).resolve() for s in members}
        if declared!=discovered or len(declared)!=len(members):
            raise ValueError(f"{split} GT coverage mismatch: missing={sorted(map(str,discovered-declared))[:20]}, outside={sorted(map(str,declared-discovered))[:20]}")
        for s in members:
            g=(root/s["gt"]).resolve()
            if not any(g.is_relative_to(r) for r in paths) or any(not any(f.is_relative_to(r) for r in paths) for f in s["paths"]):
                raise ValueError(f"{s['id']}: path outside physical split")
        if expected & discovered:raise ValueError("shared GT paths across splits")
        expected |= discovered
        report[split]={"sequences":len(members),"frames":sum(len(s["paths"]) for s in members),
                       "domains":dict(Counter(s.get("domain","unknown") for s in members)),
                       "gt_filenames":sorted(gt_names),"roots":list(map(str,paths)),
                       "derived_gt_count":len(derived),"derived_unpaired":derived_unpaired,
                       "derived_gt_mismatch":derived_gt_mismatch}
    if data_cfg is not None:
        from lib.train.data import PairDataset,ClipDataset
        if data_cfg.get("sampling_protocol") in ("kpf4_causal_all_anchors", "kpf4_causal_fixed3"):
            from lib.train.data.kpf4_dataset import KPF4ClipDataset
            ds=KPF4ClipDataset(manifest,"train",data_cfg)
        else:
            ds=(ClipDataset if data_cfg.get("clip_len",1)>1 else PairDataset)(manifest,"train",data_cfg)
        counts=Counter(i for i,_ in ds.pairs)
        missing=[s["id"] for i,s in enumerate(ds.seqs) if not counts[i]]
        if missing:raise ValueError(f"training sequences with no eligible pairs/clips: {missing}")
        report["train"]["eligible_examples"]=len(ds)
        report["train"]["eligible_by_sequence"]={s["id"]:counts[i] for i,s in enumerate(ds.seqs)}
    return report
