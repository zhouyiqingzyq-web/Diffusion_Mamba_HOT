"""Validate and summarize completed IMEC25 evaluations by checkpoint epoch."""

import argparse
import csv
import json
import math
from pathlib import Path


CONFIG = "deep_all_spatiotemporal_tmoe_clip4_in32"
EXPECTED_SEQUENCES = 80
EXPECTED_FRAMES = 14107


def read_epoch(path, epoch, names, seed, config=CONFIG):
    metric = json.loads(path.read_text())
    expected_checkpoint = f"all_ViPTrack_ep{epoch:04d}.pth.tar"
    if metric.get("config") != config or metric.get("dataset") != "IMEC25":
        raise ValueError(f"Wrong config or dataset in {path}")
    if metric.get("seed") != seed or not metric.get("checkpoint", "").endswith(expected_checkpoint):
        raise ValueError(f"Wrong seed or checkpoint in {path}")
    if metric.get("sequences") != EXPECTED_SEQUENCES or set(metric.get("per_sequence_auc", {})) != names:
        raise ValueError(f"Incomplete sequence metrics in {path}")
    diagnostics = metric.get("history_diagnostics", {})
    if set(diagnostics) != names:
        raise ValueError(f"Incomplete history diagnostics in {path}")
    frames = sum(item["tracked_frames"] + 1 for item in diagnostics.values())
    if frames != EXPECTED_FRAMES:
        raise ValueError(f"Expected {EXPECTED_FRAMES} frames, found {frames} in {path}")
    for key in ("auc", "severe_drift_sequence_rate", "severe_drift_frame_rate"):
        value = metric[key]
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"Invalid {key} in {path}: {value}")
    predictions = path.parent / "predictions"
    for name in names:
        result = predictions / f"nir-{name}.txt"
        if not result.is_file():
            raise ValueError(f"Missing predictions: {result}")
        with result.open() as stream:
            lines = sum(1 for _ in stream)
        if lines != diagnostics[name]["tracked_frames"] + 1:
            raise ValueError(f"Incomplete predictions: {result} ({lines} lines)")
    return {
        "epoch": epoch,
        "auc": metric["auc"],
        "severe_drift_sequence_rate": metric["severe_drift_sequence_rate"],
        "severe_drift_frame_rate": metric["severe_drift_frame_rate"],
        "history_updates": sum(item["history_updates"] for item in diagnostics.values()),
        "sequences": EXPECTED_SEQUENCES,
        "frames": frames,
        "seed": seed,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--config", default=CONFIG)
    parser.add_argument("--require-epoch", type=int)
    parser.add_argument("--validate-only", action="store_true",
                        help="Check completed results without writing the shared summary")
    args = parser.parse_args()
    names = {path.name for path in args.data_dir.iterdir() if path.is_dir()}
    if len(names) != EXPECTED_SEQUENCES:
        raise ValueError(f"Expected {EXPECTED_SEQUENCES} test sequences, found {len(names)}")
    root = args.root / f"seed{args.seed}"
    if args.validate_only and args.require_epoch is not None:
        metric_path = root / f"ep{args.require_epoch:04d}" / "metrics.json"
        read_epoch(metric_path, args.require_epoch, names, args.seed, args.config)
        print(f"Validated complete epoch {args.require_epoch}")
        return
    rows = []
    for metric_path in sorted(root.glob("ep[0-9][0-9][0-9][0-9]/metrics.json")):
        epoch = int(metric_path.parent.name[2:])
        rows.append(read_epoch(metric_path, epoch, names, args.seed, args.config))
    if args.require_epoch is not None and args.require_epoch not in {row["epoch"] for row in rows}:
        raise ValueError(f"Missing completed evaluation for epoch {args.require_epoch}")
    if args.validate_only:
        print(f"Validated {len(rows)} complete epochs")
        return
    root.mkdir(parents=True, exist_ok=True)
    fields = ("epoch", "auc", "severe_drift_sequence_rate", "severe_drift_frame_rate",
              "history_updates", "sequences", "frames", "seed")
    csv_file = root / "summary.csv"
    with (root / "summary.csv.tmp").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (root / "summary.csv.tmp").replace(csv_file)
    report = {"dataset": "IMEC25 test", "config": args.config, "seed": args.seed,
              "completed_epochs": [row["epoch"] for row in rows], "results": rows}
    if rows:
        report["best_completed_epoch"] = max(rows, key=lambda row: row["auc"])["epoch"]
    json_file = root / "summary.json"
    (root / "summary.json.tmp").write_text(json.dumps(report, indent=2) + "\n")
    (root / "summary.json.tmp").replace(json_file)
    print(f"Validated {len(rows)} complete epochs; summary: {csv_file}")


if __name__ == "__main__":
    main()
