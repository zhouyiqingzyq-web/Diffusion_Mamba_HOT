"""Inventory and decode every official raw/FalseColor pair without model access."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from lib.data import load_manifest, decode_paired
from lib.utils.runtime import manifest_digest


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def scan(task):
    sequence, index, raw, fc_path = task
    expected = {"VIS": 16, "NIR": 25, "RedNIR": 15}[sequence["domain"]]
    try:
        with Image.open(raw) as image:
            array = np.asarray(image)
            raw_dtype = str(array.dtype)
            raw_hw = list(array.shape[:2])
        cube, rgb, mask, meta = decode_paired(sequence, index)
        if cube.shape[0] != expected or mask.shape != (expected,):
            raise ValueError(f"native C {cube.shape[0]} != {expected}")
        if not bool(mask.all()):
            raise ValueError("masked native physical band")
        row = dict(split=sequence["split"], domain=sequence["domain"],
                   sequence=sequence["id"], frame_id=raw.stem,
                   raw_path=str(raw), fc_path=str(fc_path),
                   raw_sha256=digest(raw), fc_sha256=digest(fc_path),
                   cube_sha256=hashlib.sha256(cube.numpy().tobytes()).hexdigest(),
                   fc_rgb_sha256=hashlib.sha256(rgb.numpy().tobytes()).hexdigest(),
                   raw_dtype=raw_dtype, raw_hw=json.dumps(raw_hw),
                   cube_hw=json.dumps(list(cube.shape[-2:])),
                   fc_hw=json.dumps(list(rgb.shape[-2:])),
                   native_bands=expected, valid_bands=int(mask.sum()))
        return row, None
    except Exception as exc:
        return None, f"{sequence['id']} frame {index} {raw}: {exc}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sequences = load_manifest(args.manifest)
    if not 1 <= args.workers <= 8:
        raise ValueError("workers must be in 1..8")
    cv2.setNumThreads(0)
    counts = Counter()
    errors = []
    fields = ("split", "domain", "sequence", "frame_id", "raw_path", "fc_path",
              "raw_sha256", "fc_sha256", "cube_sha256", "fc_rgb_sha256",
              "raw_dtype", "raw_hw", "cube_hw", "fc_hw", "native_bands", "valid_bands")
    csv_path = out / "paired_frame_manifest.csv"
    completed = {}
    if args.resume and csv_path.exists():
        with csv_path.open(newline="") as prior:
            reader = csv.DictReader(prior)
            if tuple(reader.fieldnames or ()) != fields:
                raise ValueError("existing pair ledger schema mismatch")
            for row in reader:
                key = (row["sequence"], row["frame_id"])
                if key in completed:
                    raise ValueError(f"duplicate resumed pair {key}")
                completed[key] = row
                counts[(row["split"], row["domain"])] += 1
    tasks = []
    for sequence in sequences:
        if sequence["domain"] not in ("VIS", "NIR", "RedNIR"):
            errors.append(f"{sequence['id']}: unknown domain")
            continue
        for index, (raw, fc_path) in enumerate(zip(sequence["paths"], sequence["fc_paths"])):
            key = (sequence["id"], raw.stem)
            if key in completed:
                old = completed.pop(key)
                if old["raw_path"] != str(raw) or old["fc_path"] != str(fc_path):
                    raise ValueError(f"resumed pair identity changed: {key}")
            else:
                tasks.append((sequence, index, raw, fc_path))
    if completed:
        raise ValueError(f"resumed ledger contains pairs absent from manifest: {list(completed)[:5]}")
    with csv_path.open("a" if args.resume and csv_path.exists() else "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if not args.resume or not csv_path.stat().st_size:
            writer.writeheader()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for row, error in pool.map(scan, tasks):
                if error:
                    errors.append(error)
                else:
                    writer.writerow(row)
                    counts[(row["split"], row["domain"])] += 1
                total = sum(counts.values()) + len(errors)
                if total % 1000 == 0:
                    print(json.dumps({"decoded": total, "errors": len(errors)}), flush=True)
    expected_count = sum(len(s["paths"]) for s in sequences)
    report = {"manifest_sha256": manifest_digest(args.manifest),
              "sequences": len(sequences), "expected_frames": expected_count,
              "decoded_frames": sum(counts.values()),
              "by_split_domain": {f"{split}/{domain}": n for (split, domain), n in sorted(counts.items())},
              "errors": errors, "complete": not errors and sum(counts.values()) == expected_count}
    (out / "pair_decode_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "errors"}), flush=True)
    if not report["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
