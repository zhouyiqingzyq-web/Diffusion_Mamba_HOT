"""Read-only GMMT feature and tracking-head diagnostic on HOT2023 validation crops."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.config.vipt.config import cfg, update_config_from_file
from lib.models.vipt import build_viptrack
from lib.models.vipt.gmmt_target import TargetAwareFeatureGenerator
from lib.test.tracker.data_utils import PreprocessorHSI
from lib.test.utils.hann import hann2d
from lib.train.data.processing_utils import sample_target, transform_image_to_crop
from lib.utils.ce_utils import generate_mask_cond
from tracking.test_hsi_mgpus_all import X2Cube, genConfig


def feature_stats(feature, target):
    result = {
        "mean": float(feature.mean()),
        "std": float(feature.std()),
        "spatial_std": float(feature.flatten(2).std(dim=-1).mean()),
    }
    if feature.shape == target.shape:
        result["mse_to_fused"] = float(torch.mean((feature - target) ** 2))
        result["cosine_to_fused"] = float(torch.nn.functional.cosine_similarity(
            feature.flatten()[None], target.flatten()[None]))
    return result


def box_iou_cxcywh(pred, gt_xywh):
    pred_xywh = torch.stack((pred[0] - pred[2] / 2, pred[1] - pred[3] / 2,
                             pred[2], pred[3]))
    left = torch.maximum(pred_xywh[:2], gt_xywh[:2])
    right = torch.minimum(pred_xywh[:2] + pred_xywh[2:], gt_xywh[:2] + gt_xywh[2:])
    intersect = (right - left).clamp_min(0).prod()
    union = pred_xywh[2:].prod() + gt_xywh[2:].prod() - intersect
    return float(intersect / union.clamp_min(1e-9))


def head_stats(head, feature, gt_xywh, window):
    score, _, size, offset = head(feature)
    box, best = head.cal_bbox(window * score, size, offset, return_score=True)
    return {
        "oracle_crop_iou": box_iou_cxcywh(box[0], gt_xywh),
        "score_max": float(score.max()),
        "score_spatial_std": float(score.std()),
        "selected_score": float(best[0, 0]),
        "box_cxcywh": [float(v) for v in box[0]],
    }


def load_frame(rgb_path, hsi_path, domain):
    rgb = cv2.cvtColor(cv2.imread(rgb_path), cv2.COLOR_BGR2RGB)
    cell = 5 if domain == "NIR" else 4
    mosaic = cv2.imread(hsi_path, -1)
    hsi = X2Cube(mosaic, B=[cell, cell], skip=[cell, cell], bandNumber=cell * cell)
    if domain == "RedNIR":
        hsi = hsi[:, :, :-1]
    return np.concatenate((rgb, hsi), axis=2)


def diagnose_pair(model, preprocessor, window, domain, seq_name, rgb_paths, gt, hsi_paths,
                  index, sample_id, sample_steps, seed_offset):
    template_image = load_frame(rgb_paths[0], hsi_paths[0], domain)
    search_image = load_frame(rgb_paths[index], hsi_paths[index], domain)
    z_patch, z_resize, _ = sample_target(template_image, gt[0], 2.0, output_sz=128)
    x_patch, x_resize, _ = sample_target(search_image, gt[index], 4.0, output_sz=256)
    z, x = preprocessor.process(z_patch), preprocessor.process(x_patch)
    template_box = transform_image_to_crop(torch.tensor(gt[0], dtype=torch.float32),
                                           torch.tensor(gt[0], dtype=torch.float32), z_resize,
                                           torch.tensor([128, 128]), normalize=True).view(1, 4).to(z.device)
    gt_crop = transform_image_to_crop(torch.tensor(gt[index], dtype=torch.float32),
                                      torch.tensor(gt[index], dtype=torch.float32), x_resize,
                                      torch.tensor([256, 256]), normalize=True).to(x.device)
    mask = generate_mask_cond(cfg, 1, z.device, template_box)
    tokens, aux = model.backbone(z, x, ce_template_mask=mask,
                                 train_data_type=domain.lower(),
                                 return_modal_features=not model.gmmt_rgb_only_condition)
    fused = model.search_feature_map(tokens)
    if model.gmmt_rgb_only_condition:
        aux = model.rgb_only_modal_features(
            z, x, mask, None, False, domain.lower())
    prefix = "late_" if model.gmmt_condition_level == "late" else ""
    rgb, spectral = aux[prefix + "rgb_search_feature"], aux[prefix + "spectral_search_feature"]
    reference = None
    if isinstance(model.gmmt, TargetAwareFeatureGenerator):
        rgb_template = aux[prefix + "rgb_template_feature"]
        spectral_template = aux[prefix + "spectral_template_feature"]
        if not model.use_spectral_condition:
            spectral = torch.zeros_like(spectral)
            spectral_template = torch.zeros_like(spectral_template)
        rgb, spectral, reference = model.gmmt.condition_features(
            rgb_template, rgb, spectral_template, spectral, template_box,
            strict_rgb_only=model.gmmt_rgb_only_condition)
    elif not model.use_spectral_condition:
        spectral = torch.zeros_like(spectral)

    record = {"domain": domain, "sequence": seq_name, "frame_index": index,
              "features": {"fused": feature_stats(fused, fused),
                           "rgb": feature_stats(rgb, fused),
                           "spectral_prompt": feature_stats(spectral, fused)},
              "heads": {"baseline_on_fused": head_stats(model.box_head, fused, gt_crop, window),
                        "gmmt_on_fused": head_stats(model.gmmt_head, fused, gt_crop, window)}}
    if reference is not None:
        record["features"]["reference"] = feature_stats(reference, fused)
        record["heads"]["reference"] = head_stats(model.gmmt_head, reference, gt_crop, window)

    torch.manual_seed(seed_offset + sample_id)
    noise = torch.randn_like(fused)
    for time in (0, 100, 500, 900, 999):
        alpha = model.gmmt.alpha_bar[time]
        noisy = alpha.sqrt() * fused + (1 - alpha).sqrt() * noise
        predicted = model.gmmt.predict_x0(noisy, rgb, spectral,
                                           torch.full((1,), time, device=fused.device, dtype=torch.long),
                                           reference)
        key = f"train_t{time}"
        record["features"][key] = feature_stats(predicted, fused)
        record["heads"][key] = head_stats(model.gmmt_head, predicted, gt_crop, window)

    original_steps = model.gmmt.sample_steps
    for steps in sample_steps:
        torch.manual_seed(seed_offset + sample_id)
        model.gmmt.sample_steps = steps
        sampled = (model.gmmt.sample(rgb, spectral, reference)
                   if reference is not None else model.gmmt.sample(rgb, spectral))
        key = "sample_one_step" if steps == 1 else f"sample_{steps}_steps"
        record["features"][key] = feature_stats(sampled, fused)
        record["heads"][key] = head_stats(model.gmmt_head, sampled, gt_crop, window)
    model.gmmt.sample_steps = original_steps
    return record


def summarize(records):
    summary = {}
    for domain in ("VIS", "NIR", "RedNIR", "all"):
        group = [r for r in records if domain == "all" or r["domain"] == domain]
        summary[domain] = {"samples": len(group), "features": {}, "heads": {}}
        for kind in ("features", "heads"):
            for name in group[0][kind]:
                summary[domain][kind][name] = {}
                for metric, value in group[0][kind][name].items():
                    if isinstance(value, (int, float)):
                        summary[domain][kind][name][metric] = float(np.mean([r[kind][name][metric] for r in group]))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sequences-per-domain", type=int, default=4)
    parser.add_argument("--sample-steps", type=int, nargs="+", default=[1])
    parser.add_argument("--seed-offset", type=int, default=1000,
                        help="Base seed for each crop's diffusion noise")
    parser.add_argument("--drop-spectral", action="store_true",
                        help="Use the same checkpoint with the HSI condition set to zero")
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    update_config_from_file(f"experiments/vipt/{args.config}.yaml")
    model = build_viptrack(cfg, training=False).cuda().eval()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["net"], strict=True)
    if args.drop_spectral:
        model.use_spectral_condition = False
    preprocessor = PreprocessorHSI()
    window = hann2d(torch.tensor([16, 16]), centered=True).cuda()
    records = []
    for domain in ("VIS", "NIR", "RedNIR"):
        folder = Path(f"data/HOT2023/validation/HSI-{domain}")
        for sequence in sorted(p.name for p in folder.iterdir() if p.is_dir())[:args.sequences_per_domain]:
            rgb_paths, gt, hsi_paths = genConfig(str(folder / sequence), train_data_type=domain.lower())
            for index in sorted(set((1, min(10, len(gt) - 1)))):
                if index == 0 or min(gt[index][2:]) <= 0:
                    continue
                records.append(diagnose_pair(model, preprocessor, window, domain, sequence,
                                             rgb_paths, gt, hsi_paths, index, len(records),
                                             args.sample_steps, args.seed_offset))
                print(domain, sequence, index, "sample IoU",
                      round(records[-1]["heads"]["sample_one_step"]["oracle_crop_iou"], 4)
                      if 1 in args.sample_steps else "n/a", flush=True)
    result = {"config": args.config, "checkpoint": args.checkpoint,
              "seed_offset": args.seed_offset,
              "drop_spectral": args.drop_spectral, "summary": summarize(records),
              "records": records}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print("Saved", output)


if __name__ == "__main__":
    main()
