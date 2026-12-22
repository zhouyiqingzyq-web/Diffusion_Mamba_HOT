"""Audit every frame, including raw bytes and normalized decoded content."""
import argparse
import hashlib
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from lib.data import audit, decode, load_manifest
from lib.data.manifest import confirmed_shared_frame_pairs


def fast_mosaic_metadata(seqs):
    """Select the lossless integer-pixel path for uniform PNG mosaics."""
    metadata={}
    for s in seqs:
        if s["layout"]!="mosaic" or any(p.suffix.lower()!=".png" for p in s["paths"]):
            return None
        if s.get("wavelengths_nm") is not None:
            return None
        order=s["band_order"];shape=s["mosaic_shape"]
        if not order or len(set(map(tuple,order)))!=len(order) or any(not (0<=r<shape[0] and 0<=c<shape[1]) for r,c in order):
            raise ValueError(f"{s['id']}: invalid band_order")
        mask=s.get("valid_bands",[True]*len(order))
        if len(mask)!=len(order) or not any(mask):raise ValueError("invalid valid_bands")
        if not np.isfinite(float(s["value_scale"])) or not np.isfinite(float(s.get("value_offset",0))):
            raise ValueError("invalid normalization values")
        key=(tuple(shape),tuple(map(tuple,order)),tuple(mask),float(s["value_scale"]),float(s.get("value_offset",0)))
        c=len(order)
        if c in metadata and metadata[c]!=key:return None
        metadata[c]=key
    return metadata


def run(args):
    seqs=load_manifest(args.manifest)
    raw=json.loads(Path(args.manifest).read_text())
    allowed=confirmed_shared_frame_pairs(raw,seqs)
    # Keep path/group checks independent of content collisions.
    report=audit(args.manifest,False)
    report["hash_mode"]=args.hash
    fast=fast_mosaic_metadata(seqs) if args.decode or args.decoded_hash else None
    def scan_sequence(s):
        rows_out=[]
        for i,p in enumerate(s["paths"]):
            data=p.read_bytes() if args.hash or fast is not None else None
            now=[s["split"],s["id"],str(p)]
            raw_key=None;decoded_key=None;warning=None
            if args.hash:
                raw_key=hashlib.sha256(data).digest()
            if args.decode or args.decoded_hash:
                if fast is not None:
                    with Image.open(io.BytesIO(data)) as im:image=np.asarray(im)
                    mosaic_rows,mosaic_cols=s["mosaic_shape"]
                    if image.ndim!=2 or image.dtype!=np.uint16 or image.shape[0]%mosaic_rows or image.shape[1]%mosaic_cols:
                        raise ValueError(f"{p}: expected divisible uint16 PNG mosaic")
                    h,w=image.shape[0]//mosaic_rows,image.shape[1]//mosaic_cols
                    if len(s["band_order"])>args.max_bands:raise ValueError(f"{p}: too many bands")
                    if args.decoded_hash:
                        mask=s.get("valid_bands",[True]*len(s["band_order"]))
                        selected=np.stack([image[r::mosaic_rows,c::mosaic_cols] for (r,c),m in zip(s["band_order"],mask) if m],0)
                        v=np.ascontiguousarray(selected)
                        decoded_key=hashlib.sha256(str(v.shape).encode()+v.tobytes()).digest()
                else:
                    cube,m,_=decode(s,i,args.max_bands)
                    h,w=cube.shape[-2:]
                    if args.decoded_hash:
                        v=np.ascontiguousarray(cube[m].numpy())
                        decoded_key=hashlib.sha256(str(v.shape).encode()+v.tobytes()).digest()
                if s["valid"][i]:
                    box=s["boxes"][i];cx,cy=box[:2]+box[2:]/2
                    if not (0<=cx<w and 0<=cy<h):warning=[s["id"],i,"GT center outside reconstructed image"]
            rows_out.append((now,raw_key,decoded_key,warning))
        return rows_out

    known_raw={};known_decoded={};count=0;warnings=[];decoded_allowed=set()
    workers=max(1,int(getattr(args,"workers",1)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
      for sequence_rows in pool.map(scan_sequence,seqs):
        for now,raw_key,decoded_key,warning in sequence_rows:
            if args.hash:
                old=known_raw.get(raw_key)
                if old is not None and old[0]!=now[0]:
                    if (tuple(old),tuple(now)) not in allowed:report["cross_split_collisions"].append([old,now])
                else:known_raw[raw_key]=now
            if not (args.decode or args.decoded_hash):continue
            count+=1
            if count%5000==0:print(f"audited {count} decoded frames",file=sys.stderr,flush=True)
            if warning is not None:warnings.append(warning)
            if args.decoded_hash:
                old=known_decoded.get(decoded_key)
                if old is not None and old[0]!=now[0]:
                    pair=(tuple(old),tuple(now))
                    if pair in allowed:decoded_allowed.add(pair)
                    else:report["cross_split_collisions"].append([old,now])
                else:known_decoded[decoded_key]=now
    if args.decode or args.decoded_hash:
        report.update(decoded_frames=count,confirmed_decoded_shared_pairs=len(decoded_allowed),
                      coordinate_warnings_count=len(warnings),coordinate_warnings_first100=warnings[:100],
                      decoded_hash_method="selected_uint16_pixels_uniform_mosaic" if fast else "normalized_float32_cube")
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("--hash",action="store_true",help="Hash raw bytes")
    parser.add_argument("--decode",action="store_true",help="Decode every frame and check GT coordinate scale")
    parser.add_argument("--decoded-hash",action="store_true",help="Check decoded cube duplicates")
    parser.add_argument("--max-bands",type=int,default=32)
    parser.add_argument("--workers",type=int,default=8)
    result=run(parser.parse_args())
    print(json.dumps(result,indent=2))
    raise SystemExit(bool(result["cross_split_collisions"]) or bool(result.get("coordinate_warnings_count")))
