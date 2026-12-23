"""Resolve the protocol and assemble one training run."""
import json
import math
import shutil
from pathlib import Path

import torch

from lib.config import load, merge, read, ROOT, resolve_variant
from lib.data import audit
from lib.models import make_model
from lib.train.actors import DMHSTActor
from lib.train.base_functions import build_train_dataset, build_optimizer
from lib.train.trainers.tracker_trainer import TrackerTrainer
from lib.utils.runtime import select_device, seed_all, manifest_digest, json_write, env_info, source_digest


def run(args):
    args.variant = resolve_variant(args.config, args.variant)
    device = select_device(args.device)
    torch.set_num_threads(args.cpu_threads)
    c = load(args.config, args.variant, {"model.ssm_backend": args.backend,
            "train.epochs": args.epochs, "train.batch_size": args.batch_size,
            "train.workers": args.workers, "train.save_every": getattr(args, "save_every", None),
            "eval.nfe": getattr(args, "nfe", None)})
    if (device.type == "cpu" and c["model"]["ssm_backend"] == "native" and
        (c["model"]["mixer"] == "mamba" or any(c["model"].get(k) for k in
         ("spectral_ssm", "temporal_ssm", "enhanced_spectral_ssm")))):
        raise RuntimeError("native Mamba requires supported CUDA; use --backend reference for CPU checks only")
    if c["train"]["train_split"] != "train":
        raise ValueError("Training split must be named train; keep dev/test sealed")
    data, weights, domain_counts = build_train_dataset(args.manifest, c)
    manifest = json.loads(Path(args.manifest).read_text())
    official = manifest.get("protocol") == "training_validation"
    kpf4 = c["model"].get("backbone_kind") == "kpf4_dssab"
    if official:
        if kpf4:
            from lib.data.protocol import verify_training_view
            verify_training_view(args.manifest, c["data"], training_dataset=data)
        else:
            from lib.data.protocol import verify_training_view
            verify_training_view(args.manifest, training_dataset=data)
        if args.max_batches and not manifest.get("synthetic", False):
            raise ValueError("official real run cannot truncate batches")
        if c["train"]["save_every"] != 1:
            raise ValueError("official protocol requires save_every=1")
        if c["train"].get("sampling", "uniform") != "uniform":
            raise ValueError("official full coverage requires uniform sampling without replacement")
    if not kpf4 and not official:
        audit_result = audit(args.manifest)
        if audit_result["cross_split_collisions"]:
            raise ValueError("cross-split path collisions; audit manifest")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    if (out / "last.pt").exists() and not args.resume:
        raise FileExistsError("existing run; use --resume or new --out")
    seed_all(args.seed)
    digest = manifest_digest(args.manifest)
    audit_dir = getattr(args, "pair_audit_dir", None)
    if kpf4 and official and audit_dir:
        pair_report = json.loads((Path(audit_dir) / "pair_identity_audit.json").read_text())
        if (not pair_report.get("complete") or pair_report.get("manifest_sha256") != digest or
            pair_report.get("observed_frames") != pair_report.get("expected_frames") or
            pair_report.get("unapproved_collisions") or pair_report.get("errors")):
            raise ValueError("official KPF4 paired frame audit is incomplete or mismatched")
    code_sha256 = source_digest(ROOT)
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
        if c["model"].get("backbone_kind")=="kpf4_dssab" and ck.get("code_sha256")!=code_sha256:
            raise ValueError("KPF4 resume source digest mismatch")
        model = make_model(c, codec_state=ck.get("codec")).to(device)
        if c["model"].get("backbone_kind")=="kpf4_dssab":
            model.conditioner.vit.freeze_early()
    else:
        if (c["model"].get("rgb_prior") or c["model"].get("backbone_kind")=="kpf4_dssab") and not args.prior_weights:
            raise ValueError("H3_prior requires --prior-weights with a matching local ViT checkpoint")
        model = make_model(c, args.codec, prior_path=args.prior_weights).to(device)
    prior_sha256 = ck.get("prior_sha256") if ck else (manifest_digest(args.prior_weights) if args.prior_weights else None)
    if args.resume and args.prior_weights:
        raise ValueError("resume uses checkpoint prior weights, not external weights")
    if c["model"].get("backbone_kind")=="kpf4_dssab":
        from lib.train.actors.kpf4 import KPF4Actor
        actor=KPF4Actor(model)
    else:
        actor = DMHSTActor(model)
    opt, params = build_optimizer(model, c)
    scheduler = None
    if c["model"].get("backbone_kind") == "kpf4_dssab":
        from lib.train.data.kpf4_sampler import DomainBatchSampler
        batches_per_epoch = len(DomainBatchSampler(data, c["train"]["batch_size"], args.seed))
        steps_per_epoch = math.ceil(batches_per_epoch / c["train"]["grad_accum"])
        warmup = 3 * steps_per_epoch
        total_steps = c["train"]["epochs"] * steps_per_epoch
        def lr_factor(step):
            position = step + 1
            if position <= warmup:
                return position / max(1, warmup)
            phase = min(1., (position - warmup) / max(1, total_steps - warmup))
            return .1 + .9 * (1 + math.cos(math.pi * phase)) / 2
        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    amp = c["train"]["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    start = 1
    if ck:
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        if scheduler is not None:
            if "scheduler" not in ck:
                raise ValueError("KPF4 resume requires saved scheduler")
            scheduler.load_state_dict(ck["scheduler"])
            if scheduler.last_epoch != ck.get("global_optimizer_step"):
                raise ValueError("KPF4 scheduler/global optimizer step mismatch")
        start = ck["epoch"] + 1
    json_write(out / "run.json", {"config": c, "variant": args.variant, "seed": args.seed,
        "manifest_sha256": digest, "code_sha256":code_sha256, "env": env_info(device),
        "params_trainable": sum(p.numel() for p in params),
        "params_total": sum(p.numel() for p in model.parameters()),
        "training_examples": len(data), "train_domain_counts": domain_counts,
        "prior_sha256": prior_sha256, "synthetic": synthetic,
        "pretrain_load_report": getattr(model, "pretrain_report", None),
        "pair_audit_dir": str(Path(audit_dir).resolve()) if kpf4 and official and audit_dir else None,
        "pair_audit_policy": "reuse_verified_report" if kpf4 and official and audit_dir else "on_demand_load_checks"})
    if c["model"].get("backbone_kind")=="kpf4_dssab":
        import yaml
        run_root=out.parent if out.name=="checkpoints" else out
        resolved=run_root/"resolved_config.yaml"
        if resolved.exists():
            if yaml.safe_load(resolved.read_text())!=c:
                raise ValueError("existing resolved KPF4 configuration mismatch")
        else:
            resolved.write_text(yaml.safe_dump(c,sort_keys=True))
        evidence=ROOT/"docs"/"SOURCE_AUDIT_KPF4.tsv"
        if evidence.is_file() and not (run_root/"source_audit.tsv").exists():
            shutil.copy2(evidence,run_root/"source_audit.tsv")
    trainer = TrackerTrainer(actor, model, opt, scaler, params, data, weights, c, args,
                             device, out, digest, synthetic, prior_sha256, official, scheduler, code_sha256)
    trainer.train(start)
