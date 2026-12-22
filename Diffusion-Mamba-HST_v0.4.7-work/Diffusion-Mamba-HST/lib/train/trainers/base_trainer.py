"""Epoch lifecycle and immutable checkpoint publication."""
import json
import os
import torch

from lib.utils.runtime import atomic_save


class BaseTrainer:
    def __init__(self, actor, model, optimizer, scaler, params, data, weights, cfg,
                 args, device, out, digest, synthetic, prior_sha256, official):
        self.actor = actor; self.model = model; self.optimizer = optimizer
        self.scaler = scaler; self.params = params; self.data = data
        self.weights = weights; self.cfg = cfg; self.args = args; self.device = device
        self.out = out; self.digest = digest; self.synthetic = synthetic
        self.prior_sha256 = prior_sha256; self.official = official

    def train(self, start):
        for epoch in range(start, self.cfg["train"]["epochs"] + 1):
            rec = self.train_one_epoch(epoch)
            print(json.dumps(rec), flush=True)
            with (self.out / "train.jsonl").open("a") as stream:
                stream.write(json.dumps(rec) + "\n")
            self.save_checkpoint(epoch)

    def train_one_epoch(self, epoch):
        raise NotImplementedError

    def save_checkpoint(self, epoch):
        ck = {"model": self.model.state_dict(),
              "codec": self.model.codec.state_dict() if self.model.codec else None,
              "optimizer": self.optimizer.state_dict(), "scaler": self.scaler.state_dict(),
              "epoch": epoch, "seed": self.args.seed, "config": self.cfg,
              "manifest_sha256": self.digest, "variant": self.args.variant,
              "debug_max_batches": self.args.max_batches,
              "synthetic_train": self.synthetic, "prior_sha256": self.prior_sha256}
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
