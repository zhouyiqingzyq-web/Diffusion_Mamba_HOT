"""Run a short closed-loop HOT2023 stress check for one checkpoint.

The tracker centers every search crop on its own previous prediction. The
preselected stress sequences were identified from earlier full validation,
so this is a regression check, not an unbiased estimate of tracking AUC.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from diagnose_online_trajectories import summarize_sequence


DEFAULT_CASES = ("VIS/campus", "VIS/cards19", "NIR/car53",
                 "NIR/pedestrian7", "NIR/car79", "RedNIR/cards19")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", default=DEFAULT_CASES)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2],
                        help="Run each case with independent sampling seeds")
    parser.add_argument("--head-policy", choices=("generated", "original", "score_gate"),
                        default="generated")
    parser.add_argument("--sample-ensemble", type=int, default=1)
    parser.add_argument("--temporal-ablation",
                        choices=("configured", "first_only", "history", "history_state"),
                        default="configured")
    parser.add_argument("--history-guard", action="store_true")
    parser.add_argument("--max-frames", type=int, default=120)
    parser.add_argument("--minimum-auc-ratio", type=float, default=0.8)
    args = parser.parse_args()
    if (args.max_frames < 1 or args.minimum_auc_ratio <= 0 or
            args.sample_ensemble < 1 or not args.seeds):
        parser.error("max frames and minimum AUC ratio must be positive")

    root = Path(__file__).resolve().parents[1]
    checkpoint = args.checkpoint.resolve()
    output_dir = args.output_dir.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for case in args.cases:
        domain, sequence = case.split("/", 1)
        if domain not in ("VIS", "NIR", "RedNIR"):
            raise ValueError(f"Unknown domain in {case}")
        dataset_dir = root / "data/HOT2023/validation" / f"HSI-{domain}"
        truth = np.loadtxt(dataset_dir / sequence / "groundtruth_rect.txt", ndmin=2)
        baseline_file = (root / "output/train_pipeline/predictions/deep_all_baseline" /
                         domain / f"{domain.lower()}-{sequence}.txt")
        baseline = np.loadtxt(baseline_file, ndmin=2)
        frame_count = min(args.max_frames, len(truth))
        baseline_summary = summarize_sequence(truth[:frame_count], baseline[:frame_count],
                                              args.max_frames)
        runs = {}
        for seed in args.seeds:
            case_dir = output_dir / domain / sequence / f"seed{seed}"
            case_dir.mkdir(parents=True, exist_ok=True)
            prediction_dir = case_dir / "predictions"
            command = [sys.executable, "-u", str(root / "tracking/test_hsi_mgpus_all.py"),
                       "--yaml_name", args.config, "--dataset_name", "HOT23VAL",
                       "--data_path", str(dataset_dir), "--model_path", str(checkpoint),
                       "--mode", "sequential", "--threads", "1", "--num_gpus", "1",
                       "--video", sequence, "--max_frames", str(args.max_frames),
                       "--head_policy", args.head_policy,
                       "--sample_ensemble", str(args.sample_ensemble),
                       "--temporal_ablation", args.temporal_ablation,
                       "--result_dir", str(prediction_dir),
                       "--metrics_file", str(case_dir / "metrics.json"),
                       "--seed", str(seed)]
            if args.history_guard:
                command.append("--history_guard")
            with (case_dir / "evaluation.stdout.log").open("w") as log:
                subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)
            prediction = np.loadtxt(prediction_dir / f"{domain.lower()}-{sequence}.txt", ndmin=2)
            candidate_summary = summarize_sequence(truth[:len(prediction)],
                                                   prediction, args.max_frames)
            ratio = candidate_summary["auc"] / max(baseline_summary["auc"], 1e-9)
            runs[str(seed)] = {"candidate": candidate_summary, "auc_ratio": ratio}
            print(case, "seed", seed, "first", len(prediction),
                  "frames: AUC ratio", round(ratio, 3), flush=True)
        minimum_ratio = min(run["auc_ratio"] for run in runs.values())
        results[case] = {"baseline": baseline_summary, "runs": runs,
                         "minimum_auc_ratio_over_seeds": minimum_ratio,
                         "passed": minimum_ratio >= args.minimum_auc_ratio}

    result = {"checkpoint": str(checkpoint), "config": args.config,
              "max_frames": args.max_frames, "minimum_auc_ratio": args.minimum_auc_ratio,
              "seeds": args.seeds,
              "head_policy": args.head_policy,
              "sample_ensemble": args.sample_ensemble,
              "temporal_ablation": args.temporal_ablation,
              "history_guard": args.history_guard,
              "stress_cases_selected_from_prior_validation": True,
              "passed": all(case["passed"] for case in results.values()), "cases": results}
    (output_dir / "closed_loop_gate.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Saved", output_dir / "closed_loop_gate.json")
    if not result["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
