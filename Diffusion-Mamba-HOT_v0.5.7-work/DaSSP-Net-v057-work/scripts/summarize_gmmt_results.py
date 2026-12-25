"""Compare HOT2023 validation AUC for baseline, dual condition, and RGB-only models."""

import json
import sys
from pathlib import Path


def main(metrics_dir, output_file, dual_config="deep_all_gmmt",
         rgb_only_config="deep_all_gmmt_rgb_only"):
    metrics_dir = Path(metrics_dir)
    scores = {}
    for config in ("deep_all_baseline", dual_config, rgb_only_config):
        scores[config] = {}
        for domain in ("VIS", "NIR", "RedNIR"):
            source = metrics_dir / f"{config}-{domain}.json"
            record = json.loads(source.read_text())
            scores[config][domain] = record["auc"]
    gains = {
        domain: {
            "dual_minus_baseline": scores[dual_config][domain] - scores["deep_all_baseline"][domain],
            "spectral_contribution_dual_minus_rgb_only":
                scores[dual_config][domain] - scores[rgb_only_config][domain],
        }
        for domain in ("VIS", "NIR", "RedNIR")
    }
    summary = {"metric": "HOT2023 validation success AUC", "scores": scores, "gains": gains}
    Path(output_file).write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *sys.argv[3:])
