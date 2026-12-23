"""Measure native HSI scale and target/background distributions on training only."""
import argparse
import json
from pathlib import Path

import numpy as np

from lib.data import decode_paired, load_manifest
from lib.utils.runtime import json_write


def summary(x):
    a = np.asarray(x, np.float64)
    return {"count": int(a.size), "min": float(a.min()), "p01": float(np.percentile(a, 1)),
            "p50": float(np.median(a)), "p99": float(np.percentile(a, 99)),
            "max": float(a.max()), "mean": float(a.mean())}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames-per-domain", type=int, default=30)
    args = ap.parse_args()
    seqs = load_manifest(args.manifest, "train")
    result = {"scope": "deterministic training-only sample; decoder-normalized values",
              "frames_per_domain_requested": args.frames_per_domain, "domains": {}}
    for domain in ("VIS", "NIR", "RedNIR"):
        candidates = [(s, i) for s in seqs if s["domain"] == domain
                      for i in range(len(s["paths"])) if s["valid"][i]]
        indices = np.linspace(0, len(candidates)-1, args.frames_per_domain, dtype=int)
        all_values, target_values, background_values = [], [], []
        band_mins, band_maxs = [], []
        frames = []
        for j in indices:
            s, i = candidates[int(j)]
            cube, _, _, _ = decode_paired(s, i)
            arr = cube.numpy()
            h, w = arr.shape[-2:]
            x, y, bw, bh = map(float, s["boxes"][i])
            x1, y1 = max(0, int(np.floor(x))), max(0, int(np.floor(y)))
            x2, y2 = min(w, int(np.ceil(x+bw))), min(h, int(np.ceil(y+bh)))
            if x2 <= x1 or y2 <= y1:
                continue
            mask = np.zeros((h,w), bool); mask[y1:y2,x1:x2] = True
            # Bounded deterministic pixel sample avoids retaining full frames.
            all_values.append(arr.reshape(-1)[::max(1, arr.size//20000)])
            tgt = arr[:,mask].reshape(-1)
            bg = arr[:,~mask].reshape(-1)
            target_values.append(tgt[::max(1,tgt.size//10000)])
            background_values.append(bg[::max(1,bg.size//10000)])
            band_mins.append(arr.min(axis=(1,2))); band_maxs.append(arr.max(axis=(1,2)))
            frames.append({"sequence": s["id"], "frame_index": int(i),
                           "path": str(s["paths"][i]), "target_pixels": int(mask.sum())})
        result["domains"][domain] = {"frames": frames,
            "all": summary(np.concatenate(all_values)),
            "target": summary(np.concatenate(target_values)),
            "background": summary(np.concatenate(background_values)),
            "band_min_across_frames": np.min(band_mins,axis=0).tolist(),
            "band_max_across_frames": np.max(band_maxs,axis=0).tolist()}
    json_write(Path(args.out), result)
    print(json.dumps({k: {"sampled_frames": len(v["frames"]), "all": v["all"],
                          "target": v["target"], "background": v["background"]}
                      for k,v in result["domains"].items()}, indent=2))


if __name__ == "__main__":
    main()
