"""Recompute both OPE metric definitions from a completed saved prediction set."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from lib.data import load_manifest
from lib.test.evaluation.metrics import aggregate, ostrack_hot_scores, scores
from lib.utils.runtime import json_write, manifest_digest


def recompute(manifest, evaluation, out):
    evaluation = Path(evaluation).resolve()
    complete = evaluation / ".complete.json"
    if not complete.is_file():
        raise ValueError(f"incomplete evaluation: {evaluation}")
    previous = json.loads((evaluation / "metrics.json").read_text())
    protocol = previous["protocol"]
    marker = json.loads(complete.read_text())
    digest = manifest_digest(manifest)
    if protocol["manifest_sha256"] != digest or protocol["split"] != "validation":
        raise ValueError("manifest or split differs from saved evaluation")
    expected = {"manifest_sha256": digest,
                "checkpoint": protocol["checkpoint"],
                "epoch": protocol["checkpoint_epoch"],
                "variant": protocol["variant"],
                "seed": protocol["seed"]}
    if any(marker.get(key) != value for key, value in expected.items()):
        raise ValueError("completion marker differs from saved evaluation identity")
    nfe = previous["timing"]["diffusion_nfe"] or previous["timing"]["refinement_nfe"] or 1
    if marker.get("requested_nfe") != nfe:
        raise ValueError("completion marker NFE differs from saved evaluation")
    sequences = load_manifest(manifest, "validation")
    saved_rows = {row["id"]: row for row in previous["sequences"] + previous["skipped"]}
    if len(saved_rows) != len(sequences) or set(saved_rows) != {s["id"] for s in sequences}:
        raise ValueError("saved evaluation sequence set differs from manifest")
    primary, compatible = [], []
    prediction_hashes = {}
    for seq in sequences:
        row = saved_rows[seq["id"]]
        path = evaluation / "predictions" / row["prediction_file"]
        raw = path.read_bytes()
        pred = np.loadtxt(path, delimiter=",", ndmin=2)
        if pred.shape != (len(seq["paths"]), 4) or not np.isfinite(pred).all():
            raise ValueError(f"invalid prediction shape/content: {seq['id']}")
        prediction_hashes[seq["id"]] = hashlib.sha256(raw).hexdigest()
        validity = seq["valid"].copy()
        if not protocol["include_init"]:
            validity[0] = False
        if validity.any():
            score = scores(pred, seq["boxes"], validity)
            score.update(id=seq["id"], domain=seq.get("domain", "unknown"))
            primary.append(score)
        reference = ostrack_hot_scores(pred, seq["boxes"])
        reference.update(id=seq["id"], domain=seq.get("domain", "unknown"))
        compatible.append(reference)
    current = aggregate(primary)
    ref = aggregate(compatible)
    domains = {domain: aggregate([row for row in primary if row["domain"] == domain])
               for domain in sorted({row["domain"] for row in primary})}
    fields = ("AUC", "DP20", "mean_iou")
    deltas = {name: abs(current[name] - previous["metrics"][name]) for name in fields}
    ref_deltas = {name: abs(ref[name] - previous["ostrack_hot2023_compatible"]["metrics"][name])
                  for name in fields}
    domain_deltas = {domain: {name: abs(metric[name] - previous["domains"][domain][name])
                              for name in fields} for domain, metric in domains.items()}
    result = {"source_evaluation": str(evaluation), "manifest_sha256": digest,
              "checkpoint_epoch": protocol["checkpoint_epoch"],
              "checkpoint_sha256": marker["checkpoint_sha256"],
              "prediction_sha256_by_sequence": prediction_hashes,
              "sequence_count": len(sequences), "primary": current,
              "reference_compatible": ref, "domains": domains,
              "max_abs_difference_from_saved": max([*deltas.values(), *ref_deltas.values(),
                  *(value for per_domain in domain_deltas.values() for value in per_domain.values())]),
              "note": "Recomputed from rounded saved CSV predictions; source is unchanged."}
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    json_write(out, result)
    print(json.dumps({"sequence_count": result["sequence_count"],
                      "AUC": current["AUC"], "DP20": current["DP20"],
                      "max_abs_difference_from_saved": result["max_abs_difference_from_saved"]}))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--evaluation", required=True)
    p.add_argument("--out", required=True, help="new JSON path; existing results are never overwritten")
    args = p.parse_args()
    recompute(args.manifest, args.evaluation, args.out)


if __name__ == "__main__":
    main()
