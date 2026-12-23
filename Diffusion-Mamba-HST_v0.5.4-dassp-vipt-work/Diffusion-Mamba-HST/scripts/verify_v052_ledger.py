"""Verify a completed pair ledger against independent manifest identities and exceptions."""
import argparse
import csv
import hashlib
import json
import struct
from collections import Counter, defaultdict
from pathlib import Path

from lib.data import load_manifest
from lib.data.manifest import confirmed_shared_frame_pairs
from lib.utils.runtime import manifest_digest, json_write


def png_without_time_digest(path):
    """Hash PNG bytes apart from the ancillary creation-time chunk."""
    data=Path(path).read_bytes()
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(f"not PNG: {path}")
    digest=hashlib.sha256(data[:8]); offset=8
    while offset<len(data):
        if offset+12>len(data):raise ValueError(f"truncated PNG: {path}")
        length=struct.unpack(">I",data[offset:offset+4])[0]
        end=offset+12+length
        if end>len(data):raise ValueError(f"truncated PNG chunk: {path}")
        if data[offset+4:offset+8]!=b"tIME":
            digest.update(data[offset:end])
        offset=end
    return digest.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",required=True)
    parser.add_argument("--audit-dir",required=True)
    args=parser.parse_args()
    manifest=Path(args.manifest)
    directory=Path(args.audit_dir)
    base=json.loads((directory/"pair_decode_audit.json").read_text())
    if not base.get("complete") or base.get("manifest_sha256")!=manifest_digest(manifest):
        raise ValueError("incomplete or wrong-identity decode audit")
    sequences=load_manifest(manifest)
    approved=confirmed_shared_frame_pairs(json.loads(manifest.read_text()),sequences)
    approved_paths={(pair[0][2],pair[1][2]) for pair in approved}
    expected={(s["id"],raw.stem,str(raw),str(fc))
              for s in sequences for raw,fc in zip(s["paths"],s["fc_paths"])}
    observed=set()
    raw_hashes=defaultdict(list)
    cube_hashes=defaultdict(list)
    counts=Counter()
    errors=[]
    with (directory/"paired_frame_manifest.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            key=(row["sequence"],row["frame_id"],row["raw_path"],row["fc_path"])
            if key in observed:
                errors.append(f"duplicate row {key}")
            observed.add(key)
            counts[f"{row['split']}/{row['domain']}"]+=1
            if int(row["native_bands"])!=int(row["valid_bands"]):
                errors.append(f"invalid native band mask {key}")
            raw_hashes[row["raw_sha256"]].append(row)
            cube_hashes[row["cube_sha256"]].append(row)
    if observed!=expected:
        errors.append(f"missing={len(expected-observed)} extra={len(observed-expected)}")
    if dict(counts)!=base.get("by_split_domain"):
        errors.append("split/domain counts disagree with decode audit")
    collisions=[]
    approved_raw=set()
    approved_cube=set()
    for kind,groups,found in (("raw",raw_hashes,approved_raw),("decoded",cube_hashes,approved_cube)):
        for digest,rows in groups.items():
            for left_index,left in enumerate(rows):
                for right in rows[left_index+1:]:
                    if left["split"]==right["split"]:
                        continue
                    paths=(left["raw_path"],right["raw_path"])
                    if paths in approved_paths:
                        found.add(paths)
                    else:
                        collisions.append({"kind":kind,"left":left["sequence"],
                                           "right":right["sequence"],"sha256":digest})
    # The 71 confirmed target pairs have identical decoded pixels and PNG image
    # payloads. Their ancillary PNG tIME chunks differ, so whole-file SHA differs.
    approved_without_time={paths for paths in approved_paths
                           if png_without_time_digest(paths[0])==png_without_time_digest(paths[1])}
    if approved_cube!=approved_paths or approved_without_time!=approved_paths:
        errors.append(f"confirmed shared pair mismatch raw={len(approved_raw)} decoded={len(approved_cube)} png_without_time={len(approved_without_time)} expected={len(approved_paths)}")
    if collisions:
        errors.append(f"unapproved cross-split duplicate pairs={len(collisions)}")
    result={"manifest_sha256":manifest_digest(manifest),"expected_frames":len(expected),
            "observed_frames":len(observed),"counts":dict(sorted(counts.items())),
            "confirmed_shared_pair_count":len(approved_paths),
            "confirmed_raw_pair_count":len(approved_raw),"confirmed_decoded_pair_count":len(approved_cube),
            "confirmed_png_without_time_pair_count":len(approved_without_time),
            "unapproved_collisions":collisions[:100],"errors":errors,"complete":not errors}
    json_write(directory/"pair_identity_audit.json",result)
    print(json.dumps(result,indent=2),flush=True)
    if errors:
        raise SystemExit(1)


if __name__=="__main__":
    main()
