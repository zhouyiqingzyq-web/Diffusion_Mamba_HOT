"""Sample-weighted optimizer updates and detached training statistics."""
import json
import time
import torch

from lib.train.base_functions import build_train_loader
from lib.train.trainers.base_trainer import BaseTrainer
from lib.utils.runtime import seed_all, to_device


class TrackerTrainer(BaseTrainer):
    def train_one_epoch(self, epoch):
        actor = self.actor; model = self.model; opt = self.optimizer; scaler = self.scaler
        params = self.params; data = self.data; c = self.cfg; args = self.args; device = self.device
        actor.train(); seed_all(args.seed + epoch)
        dl = build_train_loader(data, self.weights, c, args.seed + epoch, device)
        total = 0.; seen = 0; valid = 0; frames = 0; pending = 0; updates = 0
        t0 = time.perf_counter(); diag_mass = None; diag_entropy = 0.; diag_n = 0
        diag_experts = None; loss_diags = {}; loss_counts = {}
        opt.zero_grad(set_to_none=True)

        def flush():
            nonlocal pending, updates
            if not pending:
                return
            scaler.unscale_(opt)
            for par in params:
                if par.grad is not None:
                    par.grad.div_(pending)
            torch.nn.utils.clip_grad_norm_(params, c["train"]["grad_clip"], error_if_nonfinite=True)
            old_scale = scaler.get_scale()
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            if scaler.get_scale() >= old_scale:
                updates += 1
            pending = 0

        for step, b in enumerate(dl):
            b = to_device(b, device)
            with torch.autocast(device_type=device.type, enabled=c["train"]["amp"] and device.type == "cuda"):
                loss, status = actor(b)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite loss epoch {epoch} step {step}")
            n = len(b["x"]); scaler.scale(loss * n).backward(); pending += n
            if (step + 1) % c["train"].get("grad_accum", 1) == 0:
                flush()
            total += float(loss.detach()) * n; seen += n
            valid += int(b["visible"].sum()); frames += b["visible"].numel()
            if (updates == 1 and step + 1 == c["train"].get("grad_accum", 1)) or (step + 1) % 500 == 0:
                print(json.dumps({"event": "train_progress", "epoch": epoch,
                                  "batches": step + 1, "samples": seen,
                                  "optimizer_updates": updates, "loss_mean": total / seen}), flush=True)
            for stat in status["frames"]:
                for name in ("diff_loss", "localization_loss", "diff_heat", "diff_geometry", "diff_background", "diff_timestep"):
                    if name in stat:
                        loss_diags[name] = loss_diags.get(name, 0.) + float(stat[name]) * n
                        loss_counts[name] = loss_counts.get(name, 0) + n
                if "group_mass" in stat:
                    mass = stat["group_mass"].float().sum(0).cpu()
                    diag_mass = mass if diag_mass is None else diag_mass + mass
                    diag_entropy += float(stat["group_entropy"].sum()) if "group_entropy" in stat else 0.
                    diag_n += len(stat["group_mass"])
                if stat.get("expert_dispatch"):
                    counts = torch.tensor(stat["expert_dispatch"])
                    diag_experts = counts if diag_experts is None else diag_experts + counts
            if args.max_batches and step + 1 >= args.max_batches:
                break
        flush()
        if self.official and not args.max_batches and seen != len(data):
            raise RuntimeError("incomplete full-epoch eligible sample traversal")
        rec = {"epoch": epoch, "loss": total / seen, "samples": seen,
               "frames": frames, "optimizer_updates": updates,
               "visible_fraction": valid / frames,
               "seconds": time.perf_counter() - t0, "debug_max_batches": args.max_batches}
        if diag_n:
            rec.update(group_mass=(diag_mass / diag_n).tolist(), group_entropy=diag_entropy / diag_n)
        if diag_experts is not None:
            rec["expert_dispatch"] = diag_experts.tolist()
        rec.update({k: v / loss_counts[k] for k, v in loss_diags.items()})
        return rec
