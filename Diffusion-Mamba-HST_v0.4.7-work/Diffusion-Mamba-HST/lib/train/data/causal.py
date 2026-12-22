"""Eligible index enumeration and causal clip selection without image decoding."""
import numpy as np


def pair_indices(sequences):
    return [(i, j) for i, s in enumerate(sequences) for j in range(1, len(s["paths"]))
            if s["valid"][j] and s["valid"][:j].any()]


def clip_indices(sequences, pairs, clip_len, span):
    return [(i, j) for i, j in pairs
            if sequences[i]["valid"][max(int(np.flatnonzero(sequences[i]["valid"])[0]) + 1,
                                         j - span + 1):j].sum() >= clip_len - 1]


def select_clip(sequences, pairs, index, cfg, rng=None):
    """Preserve the legacy sampling order and number of random draws."""
    si, j = pairs[index]; s = sequences[si]
    if rng is None: rng = np.random
    n = cfg["clip_len"]; span = cfg["clip_span"]
    first_valid = int(np.flatnonzero(s["valid"])[0]); lo = max(first_valid + 1, j - span + 1)
    prev = np.flatnonzero(s["valid"][lo:j]) + lo
    consecutive = np.arange(j - n + 1, j)
    if cfg.get("contiguous_prob", 0) and np.isin(consecutive, prev).all() and rng.rand() < cfg["contiguous_prob"]:
        selected = consecutive.tolist() + [j]
    else:
        selected = sorted(rng.choice(prev, n - 1, replace=False).tolist() + [j])
    past = np.flatnonzero(s["valid"][:selected[0]])
    zidx = int(past[0]) if rng.rand() < .7 else int(rng.choice(past))
    return si, zidx, selected
