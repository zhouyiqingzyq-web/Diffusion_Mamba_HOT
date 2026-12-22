"""One real KPF3 native training update and two causal predictions per HOT domain."""
import argparse
import json

import torch
from torch.utils.data._utils.collate import default_collate

from lib.config import load
from lib.data import load_manifest
from lib.models import make_model
from lib.train.actors import DMHSTActor
from lib.train.data import ClipDataset
from lib.utils.runtime import json_write, seed_all, to_device, sync


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch-size", type=int, default=4)
    a = p.parse_args()
    device = torch.device(a.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("native domain preflight needs CUDA")
    torch.set_num_threads(2)
    seed_all(0)
    cfg = load(a.config, "KPF3", {"model.ssm_backend": "native", "train.batch_size": a.batch_size})
    dataset = ClipDataset(a.manifest, "train", cfg["data"])
    domains = sorted({s["domain"] for s in dataset.seqs})
    rows = []
    for domain in domains:
        indices = [i for i, (si, _) in enumerate(dataset.pairs)
                   if dataset.seqs[si]["domain"] == domain][:a.batch_size]
        if len(indices) != a.batch_size:
            raise ValueError(f"domain {domain} has insufficient eligible clips")
        batch = to_device(default_collate([dataset[i] for i in indices]), device)
        model = make_model(cfg).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"])
        torch.cuda.reset_peak_memory_stats(device)
        loss, _ = DMHSTActor(model)(batch)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{domain} loss nonfinite")
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["grad_clip"], error_if_nonfinite=True)
        optimizer.step()
        sync(device)
        peak = torch.cuda.max_memory_allocated(device) / 2**20
        model.eval()
        frame = {k: v[:, 0] for k, v in batch.items() if k not in ("target", "visible")}
        frame["template_cache"] = model.encode_template(frame["z"], frame["zm"], frame["zw"])
        with torch.no_grad():
            pred1, calls1, state = model.predict(frame, 4, return_state=True)
            frame["visual_state"] = state
            frame["visual_valid"] = torch.ones(len(pred1), dtype=torch.bool, device=device)
            pred2, calls2, state2 = model.predict(frame, 4, return_state=True)
        if not torch.isfinite(pred1).all() or not torch.isfinite(pred2).all():
            raise FloatingPointError(f"{domain} online prediction nonfinite")
        row = dict(domain=domain, input_shape=list(batch["x"].shape),
                   physical_bands=sorted(set(batch["xm"].sum(-1).flatten().tolist())),
                   loss=float(loss.detach()), grad_norm=float(grad),
                   peak_allocated_mib=peak, decoder_calls=[calls1, calls2],
                   temporal_state_shape=list(state2.ssm.shape),
                   temporal_state_dtype=str(state2.ssm.dtype))
        rows.append(row)
        print(json.dumps(row), flush=True)
        del model, optimizer, batch, frame, state, state2, pred1, pred2, loss
        torch.cuda.empty_cache()
    json_write(a.out, {"variant": "KPF3", "backend": "native", "diagnostic_only": True,
                       "training_split_only": True, "rows": rows})


if __name__ == "__main__":
    main()
