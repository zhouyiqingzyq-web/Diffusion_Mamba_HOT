"""Summarize closed-loop drift from saved HOT2023 online tracker trajectories.

Every prediction in these files was produced using the tracker's previous
prediction as the next search center. This diagnostic is read-only and does
not use ground truth to form search crops.
"""

import argparse
import json
from pathlib import Path

import numpy as np


DOMAINS = ("VIS", "NIR", "RedNIR")
MODELS = {
    "baseline": "output/train_pipeline/predictions/deep_all_baseline",
    "reference": "output_target_reference_late_in32/train_pipeline/predictions/deep_all_gmmt_target_reference_late_in32",
    "residual": "output_target_residual_track_in32/train_pipeline/predictions/deep_all_gmmt_target_residual_track_in32",
}


def overlap(boxes, truth):
    """Match the benchmark's inclusive xywh IoU convention."""
    a_end = boxes[:, :2] + boxes[:, 2:] - 1
    b_end = truth[:, :2] + truth[:, 2:] - 1
    left = np.maximum(boxes[:, :2], truth[:, :2])
    right = np.minimum(a_end, b_end)
    intersect = np.maximum(right - left + 1, 0).prod(axis=1)
    area_a = boxes[:, 2:].prod(axis=1)
    area_b = truth[:, 2:].prod(axis=1)
    return intersect / np.maximum(area_a + area_b - intersect, 1e-9)


def auc(ious):
    return float(np.mean([(ious > threshold).mean()
                          for threshold in np.arange(0, 1.05, 0.05)]))


def longest_streak(mask):
    longest = current = 0
    for item in mask:
        current = current + 1 if item else 0
        longest = max(longest, current)
    return longest


def first_sustained_loss(ious, length=3, threshold=0.1):
    failed = ious < threshold
    for index in range(len(failed) - length + 1):
        if failed[index:index + length].all():
            return index
    return None


def summarize_sequence(gt, predictions, first_frames):
    if gt.shape != predictions.shape or gt.ndim != 2 or gt.shape[1] != 4:
        raise ValueError(f"Ground truth/prediction shape mismatch: {gt.shape}, {predictions.shape}")
    if not np.isfinite(predictions).all():
        raise ValueError("Predictions contain nonfinite values")
    ious = overlap(predictions, gt)
    early = ious[:min(first_frames, len(ious))]
    first_loss = first_sustained_loss(ious)
    center_delta = predictions[:, :2] + predictions[:, 2:] / 2 - gt[:, :2] - gt[:, 2:] / 2
    normalized_center_error = np.linalg.norm(center_delta / np.maximum(gt[:, 2:], 1), axis=1)
    return {"frames": len(ious), "auc": auc(ious), "early_auc": auc(early),
            "mean_iou": float(ious.mean()), "early_mean_iou": float(early.mean()),
            "first_sustained_loss_frame": first_loss,
            "longest_iou_below_0_1_streak": longest_streak(ious < 0.1),
            "normalized_center_error_at_first_loss":
                float(normalized_center_error[first_loss]) if first_loss is not None else None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--first-frames", type=int, default=60)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.first_frames < 1:
        parser.error("--first-frames must be positive")

    result = {"first_frames": args.first_frames, "models": {}, "comparisons": {}}
    for model, relative in MODELS.items():
        result["models"][model] = {}
        for domain in DOMAINS:
            root = args.project_dir / "data/HOT2023/validation" / f"HSI-{domain}"
            sequence_results = {}
            for sequence_dir in sorted(root.iterdir()):
                if not sequence_dir.is_dir():
                    continue
                prediction_file = args.project_dir / relative / domain / f"{domain.lower()}-{sequence_dir.name}.txt"
                if not prediction_file.is_file():
                    raise FileNotFoundError(prediction_file)
                gt = np.loadtxt(sequence_dir / "groundtruth_rect.txt", ndmin=2)
                predictions = np.loadtxt(prediction_file, ndmin=2)
                sequence_results[sequence_dir.name] = summarize_sequence(gt, predictions, args.first_frames)
            result["models"][model][domain] = {
                "sequences": len(sequence_results),
                "mean_auc": float(np.mean([x["auc"] for x in sequence_results.values()])),
                "mean_early_auc": float(np.mean([x["early_auc"] for x in sequence_results.values()])),
                "sequences_with_sustained_loss": sum(
                    x["first_sustained_loss_frame"] is not None for x in sequence_results.values()),
                "sequence_results": sequence_results}

    for model in ("reference", "residual"):
        result["comparisons"][model] = {}
        for domain in DOMAINS:
            baseline = result["models"]["baseline"][domain]["sequence_results"]
            current = result["models"][model][domain]["sequence_results"]
            result["comparisons"][model][domain] = {
                name: {"auc_delta": record["auc"] - baseline[name]["auc"],
                       "early_auc_delta": record["early_auc"] - baseline[name]["early_auc"],
                       "early_auc_ratio": record["early_auc"] / max(baseline[name]["early_auc"], 1e-9)}
                for name, record in current.items()}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for model in MODELS:
        for domain in DOMAINS:
            summary = result["models"][model][domain]
            print(model, domain, summary["sequences"],
                  "AUC", round(summary["mean_auc"], 4),
                  f"first{args.first_frames} AUC", round(summary["mean_early_auc"], 4),
                  "sustained losses", summary["sequences_with_sustained_loss"])
    print("Saved", args.output)


if __name__ == "__main__":
    main()
