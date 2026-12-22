"""Audit deterministic eligible-anchor and selected-frame coverage without decoding pixels."""
import argparse
from collections import Counter, defaultdict

from lib.config import load
from lib.train.data import ClipDataset
from lib.utils.runtime import json_write


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--variant", default="KP3")
    p.add_argument("--epoch", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    cfg = load(a.config, a.variant)["data"]
    data = ClipDataset(a.manifest, "train", cfg)
    data.set_epoch_seed(a.seed + a.epoch)
    selected = defaultdict(Counter)
    templates = defaultdict(Counter)
    anchors = defaultdict(Counter)
    gap_hist = Counter()
    for index, (si, anchor) in enumerate(data.pairs):
        seq = data.seqs[si]
        sid = seq["id"]
        got_si, template, searches = data.indices(index, data.sample_rng(index))
        if got_si != si or searches[-1] != anchor or template >= searches[0]:
            raise AssertionError(f"anchor mismatch at index {index}")
        if len(searches) != cfg["clip_len"] or searches != sorted(set(searches)):
            raise AssertionError(f"invalid clip at index {index}")
        if not all(seq["valid"][j] for j in searches + [template]):
            raise AssertionError(f"invalid selected frame at index {index}")
        anchors[sid][anchor] += 1
        templates[sid][template] += 1
        selected[sid].update(searches)
        gap_hist.update(b-a for a, b in zip(searches, searches[1:]))
    if sum(sum(v.values()) for v in anchors.values()) != len(data):
        raise AssertionError("eligible anchor count mismatch")
    sequences = {}
    domains = defaultdict(lambda: {"eligible_anchors": 0, "unique_search_frames": 0,
                                   "search_context_uses": 0, "unselected_valid_search_frames": 0})
    for si, seq in enumerate(data.seqs):
        sid = seq["id"]
        valid_search = {j for j in range(1, len(seq["paths"])) if seq["valid"][j] and seq["valid"][:j].any()}
        chosen = set(selected[sid])
        nanchors = sum(anchors[sid].values())
        if nanchors != len(anchors[sid]) or nanchors < 1:
            raise AssertionError(f"duplicate or absent anchor: {sid}")
        row = {"domain": seq["domain"], "physical_frames": len(seq["paths"]),
               "valid_search_candidates": len(valid_search), "eligible_anchors": nanchors,
               "unique_search_frames": len(chosen),
               "search_context_uses": sum(selected[sid].values()),
               "unique_templates": len(templates[sid]),
               "unselected_valid_search_frames": len(valid_search - chosen)}
        sequences[sid] = row
        total = domains[seq["domain"]]
        for key in total:
            total[key] += row[key]
    json_write(a.out, {"epoch": a.epoch, "seed": a.seed, "variant": a.variant,
                       "crop_mode": cfg.get("search_crop_mode", "past_gt"),
                       "eligible_anchor_indices": len(data), "sequences": sequences,
                       "domains": dict(domains), "inter_search_gap_histogram": dict(sorted(gap_hist.items()))})
    print({"anchors": len(data), "sequences": len(sequences), "domains": dict(domains)})


if __name__ == "__main__":
    main()
