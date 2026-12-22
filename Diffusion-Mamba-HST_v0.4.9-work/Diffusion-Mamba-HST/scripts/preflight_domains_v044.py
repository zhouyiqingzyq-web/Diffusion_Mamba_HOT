"""One real HOT2023 native update and two-step stream for each sensor domain."""
import argparse
import json
import time

import torch
from torch.utils.data import DataLoader, Subset

from lib.config import load
from lib.models import make_model
from lib.train.actors import DMHSTActor
from lib.train.data import ClipDataset
from lib.utils.runtime import env_info, json_write, seed_all, select_device, sync, to_device


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--batch-size", type=int, default=4)
    a = p.parse_args()
    device = select_device(a.device)
    if device.type != "cuda":
        raise RuntimeError("real native domain preflight requires CUDA")
    torch.set_num_threads(2)
    seed_all(0)
    cfg = load(a.config, "KP3", {"model.ssm_backend": "native", "train.batch_size": a.batch_size})
    if cfg["data"].get("search_crop_mode") != "gt_jitter":
        raise ValueError("expected gt_jitter effective config")
    data = ClipDataset(a.manifest, "train", cfg["data"])
    data.set_epoch_seed(1)
    model = make_model(cfg).to(device)
    actor = DMHSTActor(model)
    params = [x for x in model.parameters() if x.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"])
    rows = []
    for domain in sorted({s["domain"] for s in data.seqs}):
        indices = [i for i, (si, _) in enumerate(data.pairs) if data.seqs[si]["domain"] == domain][:a.batch_size]
        if len(indices) != a.batch_size:
            raise ValueError(f"insufficient {domain} clips")
        seed_all(100)
        batch = to_device(next(iter(DataLoader(Subset(data, indices), batch_size=a.batch_size, num_workers=0))), device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        opt.zero_grad(set_to_none=True)
        sync(device); start = time.perf_counter()
        amp = cfg["train"]["amp"]
        with torch.autocast(device_type="cuda", enabled=amp):
            loss, _ = actor(batch)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite {domain} loss")
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(params, cfg["train"]["grad_clip"], error_if_nonfinite=True)
        opt.step()
        sync(device)
        elapsed = time.perf_counter() - start
        model.eval()
        with torch.no_grad():
            frame = {k: v[:, 0] for k, v in batch.items() if k not in ("target", "visible")}
            if cfg["model"].get("template_cache"):
                frame["template_cache"] = model.encode_template(frame["z"], frame["zm"], frame["zw"])
            pred, calls, state = model.predict(frame, 4, return_state=True)
            if state is None or not torch.isfinite(pred).all():
                raise FloatingPointError(f"invalid {domain} first prediction/state")
            frame = {k: v[:, 1] for k, v in batch.items() if k not in ("target", "visible")}
            frame["visual_state"] = state
            frame["visual_valid"] = torch.ones(len(pred), dtype=torch.bool, device=device)
            if cfg["model"].get("template_cache"):
                frame["template_cache"] = model.encode_template(frame["z"], frame["zm"], frame["zw"])
            pred2, _, _ = model.predict(frame, 4, return_state=True)
            if not torch.isfinite(pred2).all():
                raise FloatingPointError(f"invalid {domain} second prediction")
        row = {"domain": domain, "indices": indices, "batch_x": list(batch["x"].shape),
               "band_count": int(batch["xm"][0, 0].sum()), "loss": float(loss.detach()),
               "grad_norm": float(grad), "seconds_train_update": elapsed,
               "peak_mib": torch.cuda.max_memory_allocated(device) / 2**20,
               "pred_finite": True, "stream_finite": True, "decoder_calls": calls}
        rows.append(row); print(json.dumps(row), flush=True)
        model.train()
    json_write(a.out, {"diagnostic_only": True, "crop_mode": "gt_jitter",
                       "environment": env_info(device), "rows": rows})


if __name__ == "__main__":
    main()
