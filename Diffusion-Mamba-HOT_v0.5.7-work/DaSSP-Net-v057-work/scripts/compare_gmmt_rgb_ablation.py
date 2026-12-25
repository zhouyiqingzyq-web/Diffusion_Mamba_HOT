"""Paired HOT2023 AUC comparison for full dual and strict RGB-input conditions."""

import argparse
import json
import re
from pathlib import Path

import numpy as np


CONFIGS = {
    "baseline": ("output", "deep_all_baseline"),
    "dual_reference": ("output_target_reference_late_in32",
                       "deep_all_gmmt_target_reference_late_in32"),
    "rgb_input_reference": ("output_target_reference_rgb_input_in32",
                            "deep_all_gmmt_target_reference_rgb_input_in32"),
}
DOMAINS = ("VIS", "NIR", "RedNIR")
SEQUENCE_AUC = re.compile(r"^video =\s*(\S+)\s*, auc =\s*([0-9.]+)", re.MULTILINE)


def read_scores(project, output_name, config, domain):
    log = project / output_name / "train_pipeline" / f"eval-{config}-{domain}.stdout.log"
    metrics = (project / output_name / "train_pipeline/metrics" /
               f"{config}-{domain}.json")
    saved = json.loads(metrics.read_text())
    scores = {name: float(auc) for name, auc in SEQUENCE_AUC.findall(log.read_text())}
    if len(scores) != saved["sequences"]:
        raise ValueError(f"Missing or duplicate per-sequence AUC in {log}")
    if abs(np.mean(list(scores.values())) - saved["auc"]) > 1e-8:
        raise ValueError(f"Per-sequence scores disagree with summary metric in {metrics}")
    return scores


def paired_comparison(left, right, rng, samples):
    names = sorted(left)
    if set(names) != set(right):
        raise ValueError("Sequence sets differ between compared models")
    differences = np.array([left[name] - right[name] for name in names])
    indexes = rng.integers(0, len(names), size=(samples, len(names)))
    estimates = differences[indexes].mean(axis=1)
    return {"sequences": len(names), "mean_auc_delta": float(differences.mean()),
            "bootstrap_95_percent_interval": [float(x) for x in np.quantile(estimates, [0.025, 0.975])],
            "improved_sequences": int((differences > 0).sum()),
            "worse_sequences": int((differences < 0).sum()),
            "per_sequence_auc_delta": dict(zip(names, differences.tolist()))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    args = parser.parse_args()
    if args.bootstrap_samples < 100:
        parser.error("--bootstrap-samples must be at least 100")
    scores = {name: {domain: read_scores(args.project_dir, output, config, domain)
                     for domain in DOMAINS}
              for name, (output, config) in CONFIGS.items()}
    rng = np.random.default_rng(2026)
    comparisons = {}
    for domain in DOMAINS:
        comparisons[domain] = {
            "dual_minus_rgb": paired_comparison(
                scores["dual_reference"][domain], scores["rgb_input_reference"][domain],
                rng, args.bootstrap_samples),
            "dual_minus_baseline": paired_comparison(
                scores["dual_reference"][domain], scores["baseline"][domain],
                rng, args.bootstrap_samples),
            "rgb_minus_baseline": paired_comparison(
                scores["rgb_input_reference"][domain], scores["baseline"][domain],
                rng, args.bootstrap_samples)}
    combined = {
        model: {f"{domain}/{sequence}": auc
                for domain in DOMAINS for sequence, auc in scores[model][domain].items()}
        for model in CONFIGS}
    comparisons["all_sequences_weighted"] = {
        "dual_minus_rgb": paired_comparison(
            combined["dual_reference"], combined["rgb_input_reference"],
            rng, args.bootstrap_samples),
        "dual_minus_baseline": paired_comparison(
            combined["dual_reference"], combined["baseline"],
            rng, args.bootstrap_samples),
        "rgb_minus_baseline": paired_comparison(
            combined["rgb_input_reference"], combined["baseline"],
            rng, args.bootstrap_samples)}
    result = {"comparison": "paired per-sequence HOT2023 validation AUC",
              "seed": 2026, "bootstrap_samples": args.bootstrap_samples,
              "bootstrap_note": "Descriptive uncertainty on the same validation set; not an independent test set",
              "comparisons": comparisons}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for domain in (*DOMAINS, "all_sequences_weighted"):
        c = comparisons[domain]["dual_minus_rgb"]
        print(domain, "dual minus RGB AUC", round(c["mean_auc_delta"], 4),
              "bootstrap interval", [round(v, 4) for v in c["bootstrap_95_percent_interval"]])
    print("Saved", args.output)


if __name__ == "__main__":
    main()
