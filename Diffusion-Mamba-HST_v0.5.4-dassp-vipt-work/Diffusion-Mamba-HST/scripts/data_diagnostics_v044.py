"""Read-only training crop distribution audit on real HOT2023 anchors."""
import argparse
import json
from collections import Counter

import numpy as np
import torch

from lib.config import load
from lib.train.data import ClipDataset
from lib.utils.runtime import json_write


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--samples-per-domain", type=int, default=32)
    a = p.parse_args()
    results = {}
    for mode in ("past_gt", "gt_jitter"):
        cfg = load("configs/hot2023_gt_jitter_v044.yaml" if mode == "gt_jitter" else
                   "configs/hot2023_training_validation.yaml", "KP3")["data"]
        data = ClipDataset(a.manifest, "train", cfg)
        data.set_epoch_seed(1)
        domain_counts = Counter(data.seqs[si]["domain"] for si, _ in data.pairs)
        rows = {}
        for domain in sorted(domain_counts):
            candidates = [idx for idx, (si, _) in enumerate(data.pairs) if data.seqs[si]["domain"] == domain]
            take = [candidates[i] for i in np.linspace(0, len(candidates)-1,
                                                       min(a.samples_per_domain, len(candidates)), dtype=int)]
            offsets = []; widths = []; visible = 0; frames = 0; bands = set(); selected = []
            for index in take:
                np.random.seed(1000 + index)
                si, zidx, search = data.indices(index, data.sample_rng(index))
                selected.append((si, zidx, search))
                np.random.seed(1000 + index)
                item = data[index]
                target = item["target"].float()
                offsets.extend((target[:, :2] - .5).abs().mean(-1).tolist())
                widths.extend(target[:, 2:].mean(-1).tolist())
                visible += int(item["visible"].sum()); frames += item["visible"].numel()
                bands.update(int(x) for x in item["xm"].sum(-1))
                if not torch.isfinite(item["x"]).all():
                    raise FloatingPointError(f"nonfinite crop {domain} {index}")
                if not zidx < search[0] or len(search) != len(set(search)) or search != sorted(search):
                    raise AssertionError(f"noncausal clip {domain} {index}")
            rows[domain] = {"eligible_anchors": len(candidates), "audited_clips": len(take),
                            "audited_search_frames": frames, "visible_fraction": visible / frames,
                            "mean_abs_target_center_offset": float(np.mean(offsets)),
                            "mean_normalized_target_size": float(np.mean(widths)),
                            "observed_valid_bands_after_augmentation": sorted(bands)}
        results[mode] = {"total_eligible_anchors": len(data), "per_domain": rows}
    json_write(a.out, {"diagnostic_only": True, "samples_per_domain": a.samples_per_domain,
                       "results": results})
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
