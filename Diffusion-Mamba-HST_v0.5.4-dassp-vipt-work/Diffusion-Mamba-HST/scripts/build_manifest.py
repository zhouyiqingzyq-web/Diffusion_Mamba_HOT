"""Build explicit sequence manifest from user-verified directory layout descriptors."""
import argparse,json
from pathlib import Path
import yaml
def build(spec,out):
    spec=Path(spec).resolve();cfg=yaml.safe_load(spec.read_text())
    root=(spec.parent/cfg["root"]).resolve()
    if not root.is_dir():raise FileNotFoundError(root)
    seqs=[]
    for region in cfg["sets"]:
        dirs=sorted(p for p in root.glob(region["sequence_glob"]) if p.is_dir())
        if not dirs:raise ValueError("no sequences for "+region["sequence_glob"])
        for path in dirs:
            rel=path.relative_to(root).as_posix()
            s={k:v for k,v in region.items() if k not in ("sequence_glob","frames_glob","gt","absence","group_prefix")}
            s["id"]=rel; s["group_id"]=region.get("group_prefix",region.get("domain",""))+"/"+path.name
            s["frames_glob"]=rel+"/"+region["frames_glob"];s["gt"]=rel+"/"+region["gt"]
            if "absence" in region:s["absence"]=rel+"/"+region["absence"]
            seqs.append(s)
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    payload={"root":str(root),"sequences":seqs}
    if cfg.get("protocol")=="training_validation":
        payload.update(protocol=cfg["protocol"],split_roots=cfg["split_roots"])
        if "derived_roots" in cfg:payload["derived_roots"]=cfg["derived_roots"]
        if "confirmed_distinct_groups" in cfg:payload["confirmed_distinct_groups"]=cfg["confirmed_distinct_groups"]
        if "confirmed_shared_frames" in cfg:payload["confirmed_shared_frames"]=cfg["confirmed_shared_frames"]
    tmp=out.with_suffix(out.suffix+".tmp")
    tmp.write_text(json.dumps(payload,indent=2,ensure_ascii=False))
    if cfg.get("protocol")=="training_validation":
        from lib.data.protocol import verify_protocol
        verify_protocol(tmp)
    tmp.replace(out)
    return out
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--layout",required=True);p.add_argument("--out",required=True);a=p.parse_args();print(build(a.layout,a.out))
