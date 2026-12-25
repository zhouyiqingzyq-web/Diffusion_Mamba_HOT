"""Replay a sequence and compare generated/original heads on the same search crop."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.test.tracker.vipt import ViPTTrack
import lib.test.parameter.vipt_hsi as tracker_parameters
from tracking.test_hsi_mgpus_all import cal_iou, genConfig
from scripts.diagnose_gmmt import load_frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--domain", choices=("VIS", "NIR", "RedNIR"), required=True)
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--max-frames", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.max_frames < 2:
        parser.error("--max-frames must be at least 2")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    params = tracker_parameters.parameters(args.config, 60)
    params.checkpoint = str(args.checkpoint.resolve())
    tracker = ViPTTrack(params)
    root = Path(__file__).resolve().parents[1] / "data/HOT2023/validation" / f"HSI-{args.domain}"
    rgb_paths, boxes, hsi_paths = genConfig(str(root / args.sequence),
                                           train_data_type=args.domain.lower())
    frames = min(args.max_frames, len(boxes))
    first = load_frame(rgb_paths[0], hsi_paths[0], args.domain)
    tracker.initialize(first, {"init_bbox": boxes[0]})
    records = []
    for index in range(1, frames):
        image = load_frame(rgb_paths[index], hsi_paths[index], args.domain)
        output = tracker.track(image, train_data_type=args.domain.lower(),
                               return_head_diagnostics=True)
        record = {"frame": index, "truth": boxes[index],
                  "generated_bbox": output["target_bbox"],
                  "generated_iou": float(cal_iou(output["target_bbox"], boxes[index])),
                  "generated_score": output["generated_head_score"],
                  "original_head_same_crop_bbox": output["original_head_same_crop_bbox"],
                  "original_head_same_crop_iou": float(cal_iou(
                      output["original_head_same_crop_bbox"], boxes[index])),
                  "original_head_same_crop_score": output["original_head_same_crop_score"]}
        records.append(record)
    result = {"config": args.config, "checkpoint": str(args.checkpoint.resolve()),
              "domain": args.domain, "sequence": args.sequence,
              "seed": args.seed, "frames": frames, "records": records}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("Saved", args.output)
    for record in records:
        if record["generated_iou"] < 0.1:
            print("First low-IoU frame", record["frame"],
                  "generated IoU", round(record["generated_iou"], 3),
                  "original head same-crop IoU", round(record["original_head_same_crop_iou"], 3))
            break


if __name__ == "__main__":
    main()
