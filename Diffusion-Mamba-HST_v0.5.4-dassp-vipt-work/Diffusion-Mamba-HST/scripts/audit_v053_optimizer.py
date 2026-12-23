"""Inspect actual KPF4 optimizer membership, rates, freeze state and prior load."""
import argparse
import json

import torch

from lib.config import load
from lib.models import make_model
from lib.train.base_functions import build_optimizer
from lib.utils.runtime import json_write


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--prior-weights", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    cfg = load(a.config, "KPF4", {"model.ssm_backend": "native"})
    model = make_model(cfg, prior_path=a.prior_weights)
    optimizer, params = build_optimizer(model, cfg)
    all_train = {id(x) for x in params}
    group_ids = [id(x) for group in optimizer.param_groups for x in group["params"]]
    if len(group_ids) != len(set(group_ids)) or set(group_ids) != all_train:
        raise ValueError("optimizer membership differs from requires_grad trainable set")
    groups = [{"name": group.get("name"), "lr": group["lr"],
               "weight_decay": group["weight_decay"],
               "tensor_count": len(group["params"]),
               "parameter_count": sum(x.numel() for x in group["params"])}
              for group in optimizer.param_groups]
    frozen = [name for name, x in model.named_parameters() if not x.requires_grad]
    report = {"groups": groups, "total_parameters": sum(x.numel() for x in model.parameters()),
              "trainable_parameters": sum(x.numel() for x in params),
              "frozen_tensors": len(frozen), "frozen_vit_block_indices":
              [i for i, block in enumerate(model.conditioner.vit.blocks)
               if all(not x.requires_grad for x in block.parameters())],
              "optimizer_membership_exact": True, "prior_load_report": model.pretrain_report,
              "scope": "CPU model/optimizer assembly; gradients and actual parameter updates require G4"}
    json_write(a.out, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
