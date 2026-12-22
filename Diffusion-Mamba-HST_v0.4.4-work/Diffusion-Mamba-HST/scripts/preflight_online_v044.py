"""Random-weight validation OPE flow and future-GT leakage diagnostic."""
import argparse
import copy
import json

import numpy as np
import torch

from lib.config import load
from lib.data import load_manifest
from lib.models import make_model
from lib.test.evaluation.metrics import scores
from lib.test.tracker.dmhst import track_sequence
from lib.utils.runtime import json_write, seed_all, select_device


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", required=True)
    a = p.parse_args()
    device = select_device(a.device)
    if device.type != "cuda":
        raise RuntimeError("native online diagnostic requires CUDA")
    torch.set_num_threads(2)
    seed_all(22)
    cfg = load(a.config, "KP3", {"model.ssm_backend": "native"})
    model = make_model(cfg).to(device).eval()
    seqs = load_manifest(a.manifest, "validation")
    s = min(seqs, key=lambda seq: len(seq["paths"]))
    with torch.no_grad():
        pred, wall, forward, calls, peak = track_sequence(model, s, cfg["data"], device, 4, 123, 0)
        altered = dict(s)
        altered["boxes"] = s["boxes"].copy()
        altered["boxes"][1:] = -999
        altered["valid"] = s["valid"].copy()
        altered["valid"][1:] = False
        pred2, _, _, _, _ = track_sequence(model, altered, cfg["data"], device, 4, 123, 0)
    if not np.array_equal(pred, pred2):
        raise AssertionError("future GT or visibility changed online predictions")
    valid = s["valid"].copy(); valid[0] = False
    metric = scores(pred, s["boxes"], valid)
    row = {"diagnostic_only": True, "random_untrained_weights": True,
           "sequence": s["id"], "domain": s["domain"], "frames": len(pred),
           "future_gt_leakage": False, "predictions_finite": bool(np.isfinite(pred).all()),
           "nfe": 4, "forward_calls": calls,
           "mean_wall_ms": float(np.mean(wall)), "mean_model_ms": float(np.mean(forward)),
           "peak_mib": peak, "diagnostic_auc": metric["AUC"]}
    json_write(a.out, row)
    print(json.dumps(row))


if __name__ == "__main__":
    main()
