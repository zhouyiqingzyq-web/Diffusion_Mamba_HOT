"""Resolve the protocol and assemble one training run."""
import json
from pathlib import Path

import torch

from lib.config import load, merge, read, ROOT
from lib.data import audit
from lib.models import make_model
from lib.train.actors import DMHSTActor
from lib.train.base_functions import build_train_dataset, build_optimizer
from lib.train.trainers.tracker_trainer import TrackerTrainer
from lib.utils.runtime import select_device, seed_all, manifest_digest, json_write, env_info


def run(args):
    device = select_device(args.device)
    torch.set_num_threads(args.cpu_threads)
    c = load(args.config, args.variant, {"model.ssm_backend": args.backend,
            "train.epochs": args.epochs, "train.batch_size": args.batch_size,
            "train.workers": args.workers, "train.save_every": getattr(args, "save_every", None)})
    if (device.type == "cpu" and c["model"]["ssm_backend"] == "native" and
        (c["model"]["mixer"] == "mamba" or any(c["model"].get(k) for k in
         ("spectral_ssm", "temporal_ssm", "enhanced_spectral_ssm")))):
        raise RuntimeError("native Mamba requires supported CUDA; use --backend reference for CPU checks only")
    if c["train"]["train_split"] != "train":
        raise ValueError("Training split must be named train; keep dev/test sealed")
    data, weights, domain_counts = build_train_dataset(args.manifest, c)
    manifest = json.loads(Path(args.manifest).read_text())
    official = manifest.get("protocol") == "training_validation"
    if official:
        from lib.data.protocol import verify_protocol
        verify_protocol(args.manifest, c["data"])
        if args.max_batches and not manifest.get("synthetic", False):
            raise ValueError("official real run cannot truncate batches")
        if c["train"]["save_every"] != 1:
            raise ValueError("official protocol requires save_every=1")
        if c["train"].get("sampling", "uniform") != "uniform":
            raise ValueError("official full coverage requires uniform sampling without replacement")
    audit_result = audit(args.manifest)
    if audit_result["cross_split_collisions"]:
        raise ValueError("cross-split path collisions; audit manifest")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    if (out / "last.pt").exists() and not args.resume:
        raise FileExistsError("existing run; use --resume or new --out")
    seed_all(args.seed)
    digest = manifest_digest(args.manifest)
    synthetic = bool(manifest.get("synthetic", False))
    if args.codec and c["model"]["object"] == "latent":
        co = torch.load(args.codec, map_location="cpu", weights_only=True)
        if co["manifest_sha256"] != digest:
            raise ValueError("codec must be fitted on same manifest")
        if co.get("debug_max_batches") and not args.max_batches:
            raise ValueError("debug codec cannot enter full training")
    ck = None
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=True)
        old = merge(read(ROOT / "configs/base.yaml"), ck["config"])
        old["train"]["epochs"] = c["train"]["epochs"]
        if (old != c or ck["manifest_sha256"] != digest or ck["seed"] != args.seed or
            ck.get("debug_max_batches", 0) != args.max_batches):
            raise ValueError("resume configuration/manifest/seed mismatch")
        model = make_model(c, codec_state=ck.get("codec")).to(device)
    else:
        if c["model"].get("rgb_prior") and not args.prior_weights:
            raise ValueError("H3_prior requires --prior-weights with a matching local ViT checkpoint")
        model = make_model(c, args.codec, prior_path=args.prior_weights).to(device)
    prior_sha256 = ck.get("prior_sha256") if ck else (manifest_digest(args.prior_weights) if args.prior_weights else None)
    if args.resume and args.prior_weights:
        raise ValueError("resume uses checkpoint prior weights, not external weights")
    actor = DMHSTActor(model)
    opt, params = build_optimizer(model, c)
    amp = c["train"]["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    start = 1
    if ck:
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        start = ck["epoch"] + 1
    json_write(out / "run.json", {"config": c, "variant": args.variant, "seed": args.seed,
        "manifest_sha256": digest, "env": env_info(device),
        "params_trainable": sum(p.numel() for p in params),
        "params_total": sum(p.numel() for p in model.parameters()),
        "training_examples": len(data), "train_domain_counts": domain_counts,
        "prior_sha256": prior_sha256, "synthetic": synthetic})
    trainer = TrackerTrainer(actor, model, opt, scaler, params, data, weights, c, args,
                             device, out, digest, synthetic, prior_sha256, official)
    trainer.train(start)
