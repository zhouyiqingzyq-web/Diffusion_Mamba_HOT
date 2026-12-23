"""Draw saved OPE predictions and GT on selected official FalseColor frames."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from lib.data import load_manifest
from lib.utils.runtime import manifest_digest


def render(manifest, evaluation, sequence_id, frame_indices, out):
    evaluation = Path(evaluation)
    if not (evaluation / ".complete.json").is_file():
        raise ValueError("evaluation is not marked complete")
    result = json.loads((evaluation / "metrics.json").read_text())
    if result["protocol"]["split"] != "validation":
        raise ValueError("expected validation OPE metrics")
    if result["protocol"]["manifest_sha256"] != manifest_digest(manifest):
        raise ValueError("evaluation and manifest identity differ")
    rows = {r["id"]: r for r in result["sequences"] + result["skipped"]}
    seqs = {s["id"]: s for s in load_manifest(manifest, "validation")}
    if sequence_id not in rows or sequence_id not in seqs:
        raise KeyError(f"sequence absent from evaluation/manifest: {sequence_id}")
    seq = seqs[sequence_id]
    if "fc_paths" not in seq:
        raise ValueError(f"{sequence_id}: no official FalseColor frames")
    pred = np.loadtxt(evaluation / "predictions" / rows[sequence_id]["prediction_file"],
                      delimiter=",", ndmin=2)
    if pred.shape != (len(seq["paths"]), 4) or not np.isfinite(pred).all():
        raise ValueError("prediction rows do not match the manifest")
    if any(index < 0 or index >= len(pred) for index in frame_indices):
        raise IndexError(f"frame indices must be within 0..{len(pred)-1}")
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"visualization output must be empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    def draw_box(canvas, box, color, label):
        x, y, w, h = map(float, box)
        if w > 0 and h > 0:
            canvas.rectangle((x, y, x+w, y+h), outline=color, width=2)
            canvas.text((max(0, x), max(0, y-12)), label, fill=color)
    for index in frame_indices:
        with Image.open(seq["fc_paths"][index]) as source:
            image = source.convert("RGB")
        canvas = ImageDraw.Draw(image)
        if seq["valid"][index]:
            draw_box(canvas, seq["boxes"][index], "#00ff00", "GT")
        draw_box(canvas, pred[index], "#ff3333", "Pred")
        image.save(out / f"{index:05d}_{seq['paths'][index].stem}.png")
    (out / "source.json").write_text(json.dumps({"evaluation":str(evaluation.resolve()),
        "sequence_id":sequence_id,"frame_indices":frame_indices,
        "prediction_file":rows[sequence_id]["prediction_file"],
        "note":"GT is drawn only after evaluation; it never enters tracking."},indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--evaluation", required=True, help="completed epoch evaluation directory")
    p.add_argument("--sequence", required=True, help="full manifest sequence ID")
    p.add_argument("--frame-index", type=int, action="append", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    render(a.manifest, a.evaluation, a.sequence, a.frame_index, a.out)


if __name__ == "__main__":
    main()
