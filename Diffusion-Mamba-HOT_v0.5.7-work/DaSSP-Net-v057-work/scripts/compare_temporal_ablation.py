"""Paired full-sequence HOT2023 validation comparison of temporal variants."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracking.test_hsi_mgpus_all import cal_iou, cal_success


DOMAINS = ("VIS", "NIR", "RedNIR")


def summarize(root, predictions):
    result = {}
    for domain in DOMAINS:
        truth_root = root / "data/HOT2023/validation" / f"HSI-{domain}"
        prediction_root = predictions / domain
        sequence_scores = {}
        drift_flags = {}
        low_frames = 0
        all_frames = 0
        for sequence in sorted(path for path in truth_root.iterdir() if path.is_dir()):
            result_file = prediction_root / f"{domain.lower()}-{sequence.name}.txt"
            if not result_file.is_file():
                raise FileNotFoundError(result_file)
            gt = np.loadtxt(sequence / "groundtruth_rect.txt", ndmin=2)
            pred = np.loadtxt(result_file, ndmin=2)
            if len(gt) != len(pred):
                raise ValueError(f"Incomplete full sequence: {result_file} ({len(pred)} / {len(gt)})")
            ious = np.array([cal_iou(a, b) for a, b in zip(pred, gt)])
            sequence_scores[sequence.name] = float(cal_success(ious).mean())
            low = ious < 0.1
            drift_flags[sequence.name] = bool(any(np.all(low[i:i + 3])
                                                   for i in range(max(len(low) - 2, 0))))
            low_frames += int(low.sum())
            all_frames += len(low)
        result[domain] = {
            "sequences": len(sequence_scores), "auc": float(np.mean(list(sequence_scores.values()))),
            "severe_drift_sequence_rate": float(np.mean(list(drift_flags.values()))),
            "severe_drift_frame_rate": low_frames / all_frames,
            "per_sequence_auc": sequence_scores, "per_sequence_severe_drift": drift_flags,
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--first-only", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--history-state", type=Path, required=True)
    parser.add_argument("--dassp-baseline", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    inputs = {"first_only": args.first_only, "history": args.history,
              "history_state": args.history_state}
    if args.dassp_baseline:
        inputs["dassp_baseline"] = args.dassp_baseline
    results = {name: summarize(root, path) for name, path in inputs.items()}
    comparison = {}
    rng = np.random.default_rng(0)
    for domain in DOMAINS:
        control = results["first_only"][domain]
        for name in ("history", "history_state"):
            current = results[name][domain]
            paired = {seq: current["per_sequence_auc"][seq] - control["per_sequence_auc"][seq]
                      for seq in control["per_sequence_auc"]}
            differences = np.array(list(paired.values()))
            bootstrap = differences[rng.integers(0, len(differences),
                                                 size=(2000, len(differences)))].mean(axis=1)
            comparison[f"{name}_minus_first_only/{domain}"] = {
                "auc_delta": current["auc"] - control["auc"],
                "paired_bootstrap_95_ci": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
                "severe_drift_sequence_rate_delta":
                    current["severe_drift_sequence_rate"] - control["severe_drift_sequence_rate"],
                "paired_per_sequence_auc_delta": paired,
            }
    report = {"dataset": "HOT2023 validation", "full_sequences": True,
              "severe_drift_definition": "at least three consecutive frames with IoU < 0.1",
              "inputs": {name: str(path) for name, path in inputs.items()},
              "results": results, "comparison": comparison}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    for domain in DOMAINS:
        print(domain, " ".join(f"{name}: AUC={results[name][domain]['auc']:.4f}, "
                               f"drift={results[name][domain]['severe_drift_sequence_rate']:.3f}"
                               for name in inputs))


if __name__ == "__main__":
    main()
