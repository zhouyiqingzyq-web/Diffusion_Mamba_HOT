"""Save reproducible real paired crops and coordinate errors from training only."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from lib.data import crop, crop_spec_kpf4, decode_paired, from_crop, load_manifest, to_crop
from lib.utils.runtime import json_write


def rgb_image(array):
    return Image.fromarray(np.uint8(np.clip(array, 0, 1) * 255), "RGB")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--factor", type=float, default=4.)
    ap.add_argument("--size", type=int, default=256)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    sequences = load_manifest(args.manifest, "train")
    rows = []
    for domain in ("VIS", "NIR", "RedNIR"):
        seq = next(s for s in sequences if s["domain"] == domain)
        index = next(i for i, b in enumerate(seq["boxes"]) if np.isfinite(b).all() and min(b[2:]) > 0)
        cube, fc, mask, _ = decode_paired(seq, index)
        box = np.asarray(seq["boxes"][index], np.float32)
        spec = crop_spec_kpf4(box, args.factor)
        normalized = to_crop(box, spec)
        recovered = from_crop(normalized, spec)
        error = float(np.abs(recovered - box).max())
        if error > 1e-3:
            raise ValueError(f"{seq['id']} geometry error {error}")
        # Diagnostic only: per-band min/max RGB makes native HSI spatial structure visible.
        channels = [0, cube.shape[0] // 2, cube.shape[0] - 1]
        hsi = crop(cube[channels], spec, args.size).permute(1, 2, 0).numpy()
        lo = np.percentile(hsi, 1, axis=(0, 1)); hi = np.percentile(hsi, 99, axis=(0, 1))
        hsi = (hsi - lo) / np.maximum(hi - lo, 1e-6)
        fc_crop = crop(fc, spec, args.size).permute(1, 2, 0).numpy()
        image = Image.new("RGB", (args.size * 2, args.size))
        image.paste(rgb_image(hsi), (0, 0)); image.paste(rgb_image(fc_crop), (args.size, 0))
        draw = ImageDraw.Draw(image)
        cx, cy, bw, bh = map(float, normalized)
        xyxy = ((cx-bw/2)*args.size, (cy-bh/2)*args.size,
                (cx+bw/2)*args.size, (cy+bh/2)*args.size)
        for dx in (0, args.size):
            draw.rectangle(tuple(v + (dx if j % 2 == 0 else 0) for j, v in enumerate(xyxy)),
                           outline="red", width=2)
        path = out / f"{domain}_training_crop.png"
        image.save(path)
        rows.append({"domain": domain, "sequence": seq["id"], "frame_index": index,
                     "raw_path": str(seq["paths"][index]), "fc_path": str(seq["fc_paths"][index]),
                     "native_bands": int(cube.shape[0]), "box_xywh": box.tolist(),
                     "crop_spec": spec.tolist(), "normalized_cxcywh": normalized.tolist(),
                     "max_roundtrip_error_px": error, "overlay": str(path),
                     "registration_scope": "paired frame, same decoded spatial grid, shared crop; physical optical registration not established"})
    report = {"samples": rows, "max_roundtrip_error_px": max(r["max_roundtrip_error_px"] for r in rows)}
    json_write(out / "crop_audit.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
