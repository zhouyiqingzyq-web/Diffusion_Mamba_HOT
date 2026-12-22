"""Full-coverage causal anchors with stable per-sample random streams."""
import hashlib
import numpy as np
import torch
from torch.utils.data import Sampler


def stable_seed(seed, epoch, index, purpose):
    key = f"{seed}:{epoch}:{index}:{purpose}".encode("ascii")
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "little")


class DomainBatchSampler(Sampler):
    """Shuffle each domain without replacement, preserve every tail batch."""
    def __init__(self, dataset, batch_size, seed):
        if batch_size < 1: raise ValueError("batch_size must be positive")
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.by_domain = {}
        for index, (sequence_index, _) in enumerate(dataset.pairs):
            domain = dataset.seqs[sequence_index]["domain"]
            self.by_domain.setdefault(domain, []).append(index)

    def __len__(self):
        return sum((len(ids) + self.batch_size - 1) // self.batch_size
                   for ids in self.by_domain.values())

    def __iter__(self):
        batches = []
        for domain in sorted(self.by_domain):
            ids = self.by_domain[domain]
            rng = torch.Generator().manual_seed(stable_seed(self.seed, 0, 0, domain))
            shuffled = torch.randperm(len(ids), generator=rng).tolist()
            ordered = [ids[j] for j in shuffled]
            batches.extend(ordered[start:start + self.batch_size]
                           for start in range(0, len(ordered), self.batch_size))
        rng = torch.Generator().manual_seed(stable_seed(self.seed, 0, 0, "batch_order"))
        yield from (batches[j] for j in torch.randperm(len(batches), generator=rng).tolist())


def anchors(sequences, cfg=None):
    result = []
    for si, sequence in enumerate(sequences):
        valid = np.asarray(sequence["valid"], dtype=bool)
        past = np.flatnonzero(valid)
        if len(past) < 2:
            raise ValueError(f"{sequence['id']}: fewer than two valid annotated frames")
        if cfg is not None and cfg.get("sampling_protocol") == "kpf4_causal_fixed3":
            span = cfg["clip_span"]
            for j in past[1:]:
                lower = max(int(past[0]) + 1, int(j) - span + 1)
                if np.count_nonzero(valid[lower:int(j)]) >= cfg["clip_len"] - 1:
                    result.append((si, int(j)))
        else:
            result.extend((si, int(j)) for j in past[1:])
    return result


def sample_indices(sequence, anchor, cfg, rng):
    valid = np.asarray(sequence["valid"], dtype=bool)
    first = int(np.flatnonzero(valid)[0])
    if anchor <= first or not valid[anchor]:
        raise ValueError("anchor must have a valid earlier template")
    max_search = cfg["clip_len"]
    lower = max(first + 1, anchor - cfg["clip_span"] + 1)
    candidates = np.flatnonzero(valid[lower:anchor]) + lower
    fixed = cfg.get("sampling_protocol") == "kpf4_causal_fixed3"
    if fixed and len(candidates) < max_search - 1:
        raise ValueError("fixed clip requires three real causal search frames")
    take = max_search - 1 if fixed else min(max_search - 1, len(candidates))
    consecutive = np.arange(anchor - max_search + 1, anchor)
    can_contiguous = (take == max_search - 1 and
                      np.isin(consecutive, candidates).all())
    if can_contiguous and rng.random_sample() < cfg.get("contiguous_prob", 0):
        searches = consecutive.tolist() + [anchor]
    elif take:
        searches = sorted(rng.choice(candidates, take, replace=False).tolist() + [anchor])
    else:
        searches = [anchor]
    templates = np.flatnonzero(valid[:searches[0]])
    if not len(templates):
        raise ValueError("no causal template for selected search")
    template = int(templates[0]) if rng.random_sample() < .7 else int(rng.choice(templates))
    return template, searches
