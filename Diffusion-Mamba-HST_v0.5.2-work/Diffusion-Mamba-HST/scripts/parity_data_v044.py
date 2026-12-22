"""Read-only same-seed tensor fingerprint for the HOT2023 training adapter."""
import argparse
import hashlib
import json
import numpy as np
import torch

from lib.config import load
from lib.train.data import ClipDataset


def digest(tensor):
    array = tensor.detach().cpu().contiguous().numpy()
    return {"shape": list(array.shape), "dtype": str(array.dtype),
            "sha256": hashlib.sha256(array.tobytes()).hexdigest()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--indices", nargs="+", type=int, default=[0, 100, 5000, 33000])
    args = p.parse_args()
    cfg = load(variant="KP3")["data"]
    data = ClipDataset(args.manifest, "train", cfg)
    out = {"length": len(data), "samples": []}
    for index in args.indices:
        np.random.seed(456 + index)
        torch.manual_seed(456 + index)
        selected = data.indices(index)
        np.random.seed(456 + index)
        torch.manual_seed(456 + index)
        item = data[index]
        out["samples"].append({"index": index, "selection": selected,
                               "tensors": {k: digest(v) for k, v in item.items()}})
    print(json.dumps(out, sort_keys=True))


if __name__ == "__main__":
    main()
