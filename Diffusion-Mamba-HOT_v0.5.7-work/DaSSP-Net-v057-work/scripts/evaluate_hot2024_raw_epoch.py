"""Evaluate one ViPT checkpoint on the HOT2024 logical test split.

HOTC2024 on this machine contains raw HSI mosaics but no FalseColor JPGs.
The three-channel input below is an explicit HSI-derived proxy, so its scores
must be labelled as proxy-RGB results rather than native false-color results.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from lib.test.tracker.vipt import ViPTTrack
from lib.test.parameter.vipt_hsi import parameters
from tracking.test_hsi_mgpus_all import X2Cube, OSTrack_HOT, cal_success


DOMAINS = {
    "HSI-VIS": {"cell": 4, "rgb_bands": (10, 6, 8), "tracker_domain": "vis"},
    "HSI-NIR": {"cell": 5, "rgb_bands": (13, 10, 0), "tracker_domain": "nir"},
    "HSI-RedNIR": {"cell": 4, "rgb_bands": (10, 7, 3), "tracker_domain": "rednir"},
}
PREFIX_DOMAINS = {domain.lower(): domain for domain in DOMAINS}


def read_records(root, manifest):
    records = []
    names = [line.strip() for line in manifest.read_text().splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    if len(names) != len(set(names)) or len(names) != 76:
        raise ValueError(f"Expected 76 unique HOT2024 test IDs, got {len(names)}")
    for name in names:
        prefix, separator, scene = name.partition("__")
        if not separator:
            raise ValueError(f"Invalid sequence ID: {name}")
        domain = PREFIX_DOMAINS.get(prefix)
        if domain is None:
            raise ValueError(f"Unknown HOT2024 domain: {name}")
        # The published logical split can include folders physically filed
        # under training; the test manifest determines membership.
        paths = [root / split / domain / scene for split in ("validation", "training")]
        sequence = next((path for path in paths if path.is_dir()), None)
        if sequence is None:
            raise FileNotFoundError(f"Missing {name} in HOTC2024")
        frames = sorted(sequence.glob("*.png"))
        annotation = sequence / "groundtruth_rect.txt"
        if not frames or not annotation.is_file():
            raise ValueError(f"Incomplete HOT2024 sequence: {sequence}")
        try:
            boxes = np.loadtxt(annotation, dtype=np.float64).reshape(-1, 4)
        except ValueError:
            boxes = np.loadtxt(annotation, delimiter=",", dtype=np.float64).reshape(-1, 4)
        if len(frames) != len(boxes):
            raise ValueError(f"Frame/annotation count mismatch: {sequence}")
        records.append((name, frames, boxes, DOMAINS[domain]))
    return records


def decode(path, spec):
    mosaic = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mosaic is None or mosaic.ndim != 2:
        raise ValueError(f"Could not read HSI mosaic: {path}")
    cell = spec["cell"]
    if mosaic.shape[0] % cell or mosaic.shape[1] % cell:
        raise ValueError(f"Invalid mosaic dimensions: {path}: {mosaic.shape}")
    cube = X2Cube(mosaic, B=[cell, cell], skip=[cell, cell], bandNumber=cell * cell)
    if spec["tracker_domain"] == "rednir":
        cube = cube[:, :, :-1]
    rgb_proxy = cube[:, :, spec["rgb_bands"]]
    return np.concatenate((rgb_proxy, cube), axis=2)


def valid_box(box, size):
    width, height = size
    x, y, w, h = box
    return (np.isfinite(box).all() and w > 0 and h > 0 and
            0 <= x + w / 2 < width and 0 <= y + h / 2 < height)


def iou_xywh(pred, truth):
    x1 = max(pred[0], truth[0])
    y1 = max(pred[1], truth[1])
    x2 = min(pred[0] + pred[2], truth[0] + truth[2])
    y2 = min(pred[1] + pred[3], truth[1] + truth[3])
    intersection = max(x2 - x1, 0) * max(y2 - y1, 0)
    union = max(pred[2] * pred[3] + truth[2] * truth[3] - intersection, 1e-9)
    return float(intersection / union)


def evaluate(args):
    records = read_records(args.data_root, args.manifest)
    args.result_dir.mkdir(parents=True, exist_ok=True)
    params = parameters(args.config, 40)
    params.checkpoint = str(args.checkpoint)
    params.temporal_ablation = "configured"
    params.multi_template_history = "configured"
    params.multi_template_query = "recurrent"
    params.history_guard = False
    params.record_frame_diagnostics = False
    tracker = ViPTTrack(params)
    wrapper = OSTrack_HOT(tracker)
    per_sequence = {}
    per_domain = {domain: [] for domain in DOMAINS}
    start_time = time.time()
    for index, (name, frames, boxes, spec) in enumerate(records, 1):
        predictions = np.full((len(frames), 4), np.nan, dtype=np.float64)
        overlaps = []
        started = False
        size = None
        for frame_id, path in enumerate(frames):
            image = decode(path, spec)
            if size is None:
                size = (image.shape[1], image.shape[0])
            truth = boxes[frame_id]
            if not started:
                if not valid_box(truth, size):
                    continue
                wrapper.initialize(image, truth.tolist())
                predictions[frame_id] = truth
                overlaps.append(1.0)
                started = True
            else:
                prediction = wrapper.track(image, spec["tracker_domain"])
                predictions[frame_id] = prediction
                if valid_box(truth, size):
                    overlaps.append(iou_xywh(prediction, truth))
        if not started:
            raise ValueError(f"No valid initialization frame: {name}")
        auc = float(cal_success(overlaps).mean())
        per_sequence[name] = {"auc": auc, "valid_frames": len(overlaps),
                              "total_frames": len(frames)}
        domain = PREFIX_DOMAINS[name.partition("__")[0]]
        per_domain[domain].append(auc)
        np.savetxt(args.result_dir / f"{name}.txt", predictions, fmt="%.6f")
        print(f"{index}/{len(records)} {name}: AUC={auc:.6f} "
              f"valid={len(overlaps)}/{len(frames)}", flush=True)
    summary = {
        "checkpoint": str(args.checkpoint), "config": args.config,
        "dataset": "HOT2024", "split": "logical_test_all_modalities",
        "input_protocol": "HSI-derived 3-band RGB proxy; no native FalseColor JPGs",
        "rgb_proxy_bands": {key: list(value["rgb_bands"]) for key, value in DOMAINS.items()},
        "sequences": len(records),
        "auc": float(np.mean([v["auc"] for v in per_sequence.values()])),
        "domains": {key: {"sequences": len(scores), "auc": float(np.mean(scores))}
                    for key, scores in per_domain.items()},
        "per_sequence": per_sequence, "seconds": time.time() - start_time,
    }
    args.metrics_file.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.metrics_file.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(summary, indent=2) + "\n")
    temporary.replace(args.metrics_file)
    print(json.dumps({"auc": summary["auc"], "domains": summary["domains"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--metrics-file", type=Path, required=True)
    arguments = parser.parse_args()
    evaluate(arguments)
