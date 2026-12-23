"""Epoch lifecycle and immutable checkpoint publication."""
import json
import os
import csv
import hashlib
import torch

from lib.utils.runtime import atomic_save


class BaseTrainer:
    def __init__(self, actor, model, optimizer, scaler, params, data, weights, cfg,
                 args, device, out, digest, synthetic, prior_sha256, official, scheduler=None, code_sha256=None):
        self.actor = actor; self.model = model; self.optimizer = optimizer
        self.scaler = scaler; self.params = params; self.data = data
        self.weights = weights; self.cfg = cfg; self.args = args; self.device = device
        self.out = out; self.digest = digest; self.synthetic = synthetic
        self.prior_sha256 = prior_sha256; self.official = official
        self.scheduler = scheduler
        self.code_sha256 = code_sha256
        self.global_optimizer_step = scheduler.last_epoch if scheduler is not None else 0

    def train(self, start):
        kpf4 = self.cfg["model"].get("backbone_kind") == "kpf4_dssab"
        self.tb = None
        if kpf4:
            from torch.utils.tensorboard import SummaryWriter
            self.tb = SummaryWriter(str(self.out.parent / "tensorboard" / "train"),
                                    purge_step=None)
        try:
            for epoch in range(start, self.cfg["train"]["epochs"] + 1):
                rec = self.train_one_epoch(epoch)
                self.save_checkpoint(epoch)
                if self.cfg["model"].get("backbone_kind") == "kpf4_dssab":
                    path = self.out / f"epoch_{epoch:03}.pt"
                    digest = hashlib.sha256()
                    with path.open("rb") as stream:
                        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                            digest.update(chunk)
                    rec.update(checkpoint=str(path.resolve()), checkpoint_sha256=digest.hexdigest())
                    csv_path = self.out / "train_epochs.csv"
                    exists = csv_path.exists()
                    fields = ["epoch", "loss", "samples", "eligible_anchors", "unique_seen",
                              "duplicate_anchors", "loaded_unique", "forwarded_unique",
                              "optimizer_consumed_unique", "supervised_frames", "padded_slots", "visible_fraction",
                              "outside_crop", "geometry_invalid", "domain_anchors", "clip_length_hist", "search_gap_hist",
                              "seconds", "optimizer_updates", "global_optimizer_step", "amp_skipped_steps", "grad_norm_before_clip",
                              "lr_new", "lr_vit_last4", "lr_vipt_hsi", "loss_base", "loss_final", "diff_loss",
                              "spectral_aux", "iou_base_argmax", "iou_final_argmax",
                              "checkpoint", "checkpoint_sha256"]
                    with csv_path.open("a", newline="") as stream:
                        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
                        if not exists: writer.writeheader()
                        writer.writerow(rec)
                print(json.dumps(rec), flush=True)
                with (self.out / "train.jsonl").open("a") as stream:
                    stream.write(json.dumps(rec) + "\n")
                if self.tb is not None:
                    for key,value in rec.items():
                        if isinstance(value,(int,float)) and not isinstance(value,bool):
                            self.tb.add_scalar("train/epoch/"+key,value,epoch)
                    self.tb.flush()
        finally:
            if self.tb is not None:self.tb.close()

    def train_one_epoch(self, epoch):
        raise NotImplementedError

    def save_checkpoint(self, epoch):
        ck = {"model": self.model.state_dict(),
              "codec": self.model.codec.state_dict() if self.model.codec else None,
              "optimizer": self.optimizer.state_dict(), "scaler": self.scaler.state_dict(),
              "scheduler": self.scheduler.state_dict() if self.scheduler is not None else None,
              "global_optimizer_step": self.global_optimizer_step,
              "epoch": epoch, "epoch_seed": self.args.seed+epoch, "seed": self.args.seed, "config": self.cfg,
              "manifest_sha256": self.digest, "variant": self.args.variant,
              "debug_max_batches": self.args.max_batches,
              "synthetic_train": self.synthetic, "prior_sha256": self.prior_sha256}
        if self.code_sha256 is not None: ck["code_sha256"] = self.code_sha256
        if epoch % self.cfg["train"]["save_every"] == 0 or epoch == self.cfg["train"]["epochs"]:
            path = self.out / f"epoch_{epoch:03}.pt"
            if path.exists():
                raise FileExistsError(f"refusing to overwrite epoch checkpoint {path}")
            tmp = path.with_suffix(path.suffix + ".tmp")
            torch.save(ck, tmp)
            probe = torch.load(tmp, map_location="cpu", weights_only=True)
            if (probe.get("epoch") != epoch or probe.get("manifest_sha256") != self.digest or
                set(probe.get("model", {})) != set(ck["model"])):
                raise ValueError("checkpoint verification failed before publication")
            os.link(tmp, path)  # Atomic publication; fails rather than overwriting an existing epoch.
            tmp.unlink()
        atomic_save(ck, self.out / "last.pt")
