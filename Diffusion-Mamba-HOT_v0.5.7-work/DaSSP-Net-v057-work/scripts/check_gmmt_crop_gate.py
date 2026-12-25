"""Gate full online evaluation on held-out crop reconstruction and tracking."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("diagnostic_json")
    parser.add_argument("gate_json")
    parser.add_argument("--minimum-cosine", type=float, default=0.55)
    parser.add_argument("--minimum-iou-ratio", type=float, default=0.75)
    args = parser.parse_args()

    diagnosis = json.loads(Path(args.diagnostic_json).read_text())
    results = {}
    for domain in ("VIS", "NIR", "RedNIR"):
        section = diagnosis["summary"][domain]
        cosine = section["features"]["sample_one_step"]["cosine_to_fused"]
        sample_iou = section["heads"]["sample_one_step"]["oracle_crop_iou"]
        fused_iou = section["heads"]["gmmt_on_fused"]["oracle_crop_iou"]
        ratio = sample_iou / max(fused_iou, 1e-9)
        results[domain] = {"samples": section["samples"], "sample_cosine": cosine,
                           "sample_iou": sample_iou, "fused_head_iou": fused_iou,
                           "iou_ratio": ratio,
                           "passed": section["samples"] >= 8 and
                           cosine >= args.minimum_cosine and ratio >= args.minimum_iou_ratio}
    passed = all(value["passed"] for value in results.values())
    result = {"passed": passed, "minimum_cosine": args.minimum_cosine,
              "minimum_iou_ratio": args.minimum_iou_ratio, "domains": results}
    output = Path(args.gate_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
