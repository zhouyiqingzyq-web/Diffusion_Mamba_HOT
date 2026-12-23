"""Sample-weighted optimizer updates and detached training statistics."""
import json
import time
import csv
from collections import Counter
import torch

from lib.train.base_functions import build_train_loader
from lib.train.trainers.base_trainer import BaseTrainer
from lib.utils.runtime import seed_all, to_device
from lib.utils.runtime import json_write


def format_kpf4_progress(progress):
    """Human-readable train line; all losses and IoU are running epoch means."""
    parts = [
        f"[train: {progress['epoch']}, {progress['batches']} / {progress['batches_total']}]",
        f"FPS: {progress['fps_epoch']:.1f} ({progress['fps_window']:.1f})",
        f"DataTime: {progress['data_time_s_mean']:.3f} ({progress['data_time_s_window']:.3f})",
        f"ForwardTime: {progress['forward_time_s_window']:.3f}",
        f"TotalTime: {progress['total_time_s_mean']:.3f}",
        f"Loss/total: {progress['loss_mean']:.5f}",
    ]
    if "backward_time_s_window" in progress:
        parts.insert(4, f"BackwardTime: {progress['backward_time_s_window']:.3f}")
    if "eta_s" in progress:
        eta = max(0, int(progress["eta_s"]))
        parts.append(f"ETA: {eta // 3600:02d}:{eta // 60 % 60:02d}:{eta % 60:02d}")
    if "clip_fps_epoch" in progress:
        parts.insert(2, f"ClipFPS: {progress['clip_fps_epoch']:.1f} ({progress['clip_fps_window']:.1f})")
    for label, key in (("base", "loss_base"), ("final", "loss_final"),
                       ("giou", "final_giou"), ("l1", "final_l1"),
                       ("location", "final_focal"), ("diff", "diff_loss")):
        value = progress["loss_components"].get(key)
        if value is not None:
            parts.append(f"Loss/{label}: {value:.5f}")
    iou = progress["loss_components"].get("iou_final_argmax")
    if iou is not None:
        parts.append(f"IoU: {iou:.5f}")
        if progress.get("iou_final_window") is not None:
            parts.append(f"IoU/window: {progress['iou_final_window']:.5f}")
    base_iou = progress["loss_components"].get("iou_base_argmax")
    if base_iou is not None:
        parts.append(f"IoU/base: {base_iou:.5f}")
    if iou is not None:
        parts.append(f"IoU/final: {iou:.5f}")
    for name, label in (("new", "new"), ("vit_last4", "vit"),
                        ("vipt_hsi", "vipt_hsi")):
        if name in progress.get("lr", {}):
            parts.append(f"LR/{label}: {progress['lr'][name]:.6e}")
    return parts[0] + " " + "  ,  ".join(parts[1:])


class TrackerTrainer(BaseTrainer):
    def train_one_epoch(self, epoch):
        actor = self.actor; model = self.model; opt = self.optimizer; scaler = self.scaler
        params = self.params; data = self.data; c = self.cfg; args = self.args; device = self.device
        actor.train(); seed_all(args.seed + epoch)
        dl = build_train_loader(data, self.weights, c, args.seed + epoch, device)
        total = 0.; seen = 0; valid = 0; frames = 0; pending = 0; updates = 0
        weighted_seen=0; seen_ids=set(); duplicate_ids=0
        loaded_order=[];forwarded_order=[];optimizer_consumed=set();pending_ids=[]
        kpf4=c["model"].get("backbone_kind")=="kpf4_dssab"
        t0 = time.perf_counter(); last_iter_end = t0
        epoch_data_s = 0.; epoch_total_s = 0.
        window_data_s = 0.; window_total_s = 0.; window_frames = 0; window_clips = 0; window_batches = 0
        forward_events = []; backward_events = []
        window_forward_enqueue_s = 0.; window_backward_enqueue_s = 0.
        window_iou_sum = 0.; window_iou_count = 0
        diag_mass = None; diag_entropy = 0.; diag_n = 0
        diag_experts = None; loss_diags = {}; loss_counts = {}
        amp_skipped = 0; grad_norm_sum = 0.; grad_norm_count = 0
        step_log = self.out / "train_steps.jsonl"
        domain_counts=Counter();clip_lengths=Counter();gap_counts=Counter()
        outside_crop=0;geometry_invalid=0
        first_domain_pending={}; first_domain_logged=set()
        first_domain_log=self.out/"first_domain_batches.jsonl"
        opt.zero_grad(set_to_none=True)

        def flush():
            nonlocal pending, updates, amp_skipped, grad_norm_sum, grad_norm_count
            nonlocal pending_ids
            if not pending:
                return
            scaler.unscale_(opt)
            for par in params:
                if par.grad is not None:
                    par.grad.div_(pending)
            grad_norm = torch.nn.utils.clip_grad_norm_(params, c["train"]["grad_clip"], error_if_nonfinite=True)
            grad_norm_sum += float(grad_norm); grad_norm_count += 1
            probe=next((p for p in params if p.grad is not None),None) if first_domain_pending else None
            before=probe.detach().clone() if probe is not None else None
            old_scale = scaler.get_scale()
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            updated=scaler.get_scale() >= old_scale
            if updated:
                updates += 1
                self.global_optimizer_step += 1
                optimizer_consumed.update(pending_ids)
                if self.scheduler is not None: self.scheduler.step()
            else:
                amp_skipped += 1
            if first_domain_pending:
                delta=float((probe.detach()-before).abs().max()) if probe is not None else None
                with first_domain_log.open("a") as stream:
                    for domain, record in first_domain_pending.items():
                        record.update(optimizer_updated=updated, amp_skipped=not updated,
                            global_optimizer_step=self.global_optimizer_step,
                            grad_norm_before_clip=float(grad_norm),
                            probe_parameter_max_abs_update=delta)
                        stream.write(json.dumps(record)+"\n")
                        first_domain_logged.add(domain)
                        print("FIRST_DOMAIN_BATCH "+json.dumps(record),flush=True)
                first_domain_pending.clear()
            pending = 0
            pending_ids = []

        for step, b in enumerate(dl):
            batch_start = time.perf_counter()
            data_s = batch_start - last_iter_end
            b = to_device(b, device)
            ids=b["sample_id"].tolist() if kpf4 else []
            if kpf4:
                domains={data.seqs[data.pairs[i][0]]["domain"] for i in ids}
                if len(domains)!=1 or b["x"].shape[2]!={"RedNIR":15,"VIS":16,"NIR":25}[next(iter(domains))]:
                    raise ValueError(f"mixed domain or wrong native C at epoch {epoch} batch {step+1}")
                loaded_order.extend(ids)
            h2d_done = time.perf_counter()
            if kpf4 and device.type == "cuda":
                forward_start = torch.cuda.Event(enable_timing=True)
                forward_end = torch.cuda.Event(enable_timing=True)
                forward_start.record()
            with torch.autocast(device_type=device.type, enabled=c["train"]["amp"] and device.type == "cuda"):
                loss, status = actor(b)
            if kpf4 and device.type == "cuda":
                forward_end.record()
                forward_events.append((forward_start, forward_end))
            forward_done = time.perf_counter()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite loss epoch {epoch} step {step}")
            n = len(b["x"])
            effective = int(b["temporal_valid"].sum()) if kpf4 else n
            if kpf4 and device.type == "cuda":
                backward_start = torch.cuda.Event(enable_timing=True)
                backward_end = torch.cuda.Event(enable_timing=True)
                backward_start.record()
            scaler.scale(loss * effective).backward(); pending += effective
            if kpf4 and device.type == "cuda":
                backward_end.record()
                backward_events.append((backward_start, backward_end))
            if kpf4:
                forwarded_order.extend(ids)
                pending_ids.extend(ids)
                domain=next(iter(domains))
                if epoch==1 and domain not in first_domain_logged and domain not in first_domain_pending:
                    grads=[p.grad for p in params if p.grad is not None]
                    first_domain_pending[domain]={"epoch":epoch,"batch":step+1,"domain":domain,
                        "sample_ids":ids,"x_shape":list(b["x"].shape),"z_shape":list(b["z"].shape),
                        "x_fc_shape":list(b["xfc"].shape) if "xfc" in b else None,
                        "valid_search_frames":effective,"visible_frames":int(b["visible"].sum()),
                        "loss":float(loss.detach()),"grad_tensors":len(grads),
                        "grad_all_finite":all(bool(torch.isfinite(g).all()) for g in grads)}
            backward_done = time.perf_counter()
            if (step + 1) % c["train"].get("grad_accum", 1) == 0:
                flush()
            total += float(loss.detach()) * effective; weighted_seen+=effective; seen += n
            valid += int(b["visible"].sum()); frames += effective if kpf4 else b["visible"].numel()
            if kpf4:
                duplicate_ids+=sum(i in seen_ids for i in ids);seen_ids.update(ids)
                domain_counts.update(data.seqs[data.pairs[i][0]]["domain"] for i in ids)
                lengths=b["temporal_valid"].sum(1).tolist();clip_lengths.update(int(v) for v in lengths)
                source=b["source_index"].cpu().numpy()
                for i,length in enumerate(lengths):
                    gap_counts.update(int(v) for v in (source[i,1:int(length)]-source[i,:int(length)-1]))
                outside_crop+=int((b["temporal_valid"] & ~b["center_in_crop"]).sum())
                geometry_invalid+=int((b["temporal_valid"] & ~b["geom_representable"]).sum())
            for stat in status["frames"]:
                stat_n=stat.get("active_count",n)
                for name in ("loss_base", "loss_final", "base_focal", "base_l1", "base_giou",
                             "final_focal", "final_l1", "final_giou", "diff_loss", "diff_heat",
                             "diff_geometry", "diff_background", "spectral_aux", "diff_timestep",
                             "iou_base_argmax", "iou_final_argmax", "localization_loss"):
                    if name in stat:
                        loss_diags[name] = loss_diags.get(name, 0.) + float(stat[name]) * stat_n
                        loss_counts[name] = loss_counts.get(name, 0) + stat_n
                        if name == "iou_final_argmax":
                            window_iou_sum += float(stat[name]) * stat_n
                            window_iou_count += stat_n
                if "group_mass" in stat:
                    mass = stat["group_mass"].float().sum(0).cpu()
                    diag_mass = mass if diag_mass is None else diag_mass + mass
                    diag_entropy += float(stat["group_entropy"].sum()) if "group_entropy" in stat else 0.
                    diag_n += len(stat["group_mass"])
                if stat.get("expert_dispatch"):
                    counts = torch.tensor(stat["expert_dispatch"])
                    diag_experts = counts if diag_experts is None else diag_experts + counts
            iter_done = time.perf_counter()
            iter_s = iter_done - last_iter_end
            last_iter_end = iter_done
            epoch_data_s += data_s; epoch_total_s += iter_s
            window_data_s += data_s; window_total_s += iter_s
            window_frames += effective; window_clips += n; window_batches += 1
            window_forward_enqueue_s += forward_done - h2d_done
            window_backward_enqueue_s += backward_done - forward_done
            interval=50 if kpf4 else 500
            if kpf4 and ((step == 0) or (step + 1) % interval == 0 or step + 1 == len(dl)):
                if device.type == "cuda":
                    forward_events[-1][1].synchronize()
                    forward_s = sum(start.elapsed_time(end) for start, end in forward_events) / (1000 * window_batches)
                    backward_events[-1][1].synchronize()
                    backward_s = sum(start.elapsed_time(end) for start, end in backward_events) / (1000 * window_batches)
                else:
                    forward_s = window_forward_enqueue_s / window_batches
                    backward_s = window_backward_enqueue_s / window_batches
                progress = {"event": "train_progress", "epoch": epoch,
                                  "batches": step + 1, "batches_total": len(dl), "samples": seen,
                                  "valid_search_frames":weighted_seen,
                                  "unique_anchors":len(seen_ids),
                                  "optimizer_updates": updates,
                                  "global_optimizer_step":self.global_optimizer_step,
                                  "amp_skipped_steps":amp_skipped,
                                  "loss_mean": total / weighted_seen,
                                  "loss_components":{key:loss_diags[key]/loss_counts[key] for key in loss_diags},
                                  "fps_epoch":weighted_seen/epoch_total_s,
                                  "fps_window":window_frames/window_total_s,
                                  "clip_fps_epoch":seen/epoch_total_s,
                                  "clip_fps_window":window_clips/window_total_s,
                                  "data_time_s_mean":epoch_data_s/(step+1),
                                  "data_time_s_window":window_data_s/window_batches,
                                  "forward_time_s_window":forward_s,
                                  "backward_time_s_window":backward_s,
                                  "total_time_s_mean":epoch_total_s/(step+1),
                                  "eta_s":epoch_total_s/(step+1)*((len(dl)-step-1)+
                                      (c["train"]["epochs"]-epoch)*len(dl)),
                                  "iou_final_window":window_iou_sum/window_iou_count if window_iou_count else None,
                                  "lr":{g.get("name",str(i)):g["lr"] for i,g in enumerate(opt.param_groups)},
                                  "h2d_enqueue_s":h2d_done-batch_start,
                                  "forward_enqueue_s":forward_done-h2d_done,
                                  "backward_enqueue_s":backward_done-forward_done,
                                  "elapsed_s":time.perf_counter()-t0,
                                  "cuda_peak_allocated_mib":torch.cuda.max_memory_allocated(device)/2**20 if device.type=="cuda" else None}
                with step_log.open("a") as stream: stream.write(json.dumps(progress)+"\n")
                json_write(self.out/"train_progress.json",progress)
                if self.tb is not None:
                    microstep=(epoch-1)*len(dl)+step+1
                    self.tb.add_scalar("train/step/loss_total_mean",progress["loss_mean"],microstep)
                    self.tb.add_scalar("train/step/supervised_frames",weighted_seen,microstep)
                    for group,rate in progress["lr"].items():
                        self.tb.add_scalar("train/step/lr_"+group,rate,microstep)
                print(format_kpf4_progress(progress), flush=True)
                forward_events.clear(); backward_events.clear()
                window_forward_enqueue_s = 0.; window_backward_enqueue_s = 0.
                window_iou_sum = 0.; window_iou_count = 0
                window_data_s = 0.; window_total_s = 0.; window_frames = 0; window_clips = 0; window_batches = 0
                last_iter_end = time.perf_counter()
            elif not kpf4 and ((updates == 1 and step + 1 == c["train"].get("grad_accum", 1)) or (step + 1) % interval == 0):
                print(json.dumps({"event":"train_progress","epoch":epoch,"batches":step+1,
                                  "samples":seen,"optimizer_updates":updates,
                                  "loss_mean":total/weighted_seen}),flush=True)
            if args.max_batches and step + 1 >= args.max_batches:
                break
        flush()
        if self.official and not args.max_batches and seen != len(data):
            raise RuntimeError("incomplete full-epoch eligible sample traversal")
        if kpf4 and self.official and not args.max_batches and (len(seen_ids)!=len(data) or duplicate_ids):
            raise RuntimeError(f"KPF4 anchor identity coverage failed: {len(seen_ids)}/{len(data)}, duplicates={duplicate_ids}")
        if kpf4 and self.official and not args.max_batches:
            expected=set(range(len(data)))
            if (set(loaded_order)!=expected or set(forwarded_order)!=expected or
                optimizer_consumed!=expected or len(loaded_order)!=len(data) or
                len(forwarded_order)!=len(data)):
                raise RuntimeError("KPF4 loaded/forwarded/optimizer-consumed anchor ledger mismatch")
        if kpf4:
            ledger=self.out/f"epoch_{epoch:03}_anchor_ledger.csv"
            if ledger.exists():raise FileExistsError(ledger)
            forwarded_set=set(forwarded_order)
            with ledger.open("w",newline="") as stream:
                writer=csv.writer(stream)
                writer.writerow(["sample_id","domain","loaded_order","forwarded","optimizer_consumed"])
                for order,index in enumerate(loaded_order,1):
                    domain=data.seqs[data.pairs[index][0]]["domain"]
                    writer.writerow([index,domain,order,int(index in forwarded_set),int(index in optimizer_consumed)])
        rec = {"epoch": epoch, "loss": total / weighted_seen, "samples": seen,
               "frames": frames, "optimizer_updates": updates,
               "global_optimizer_step":self.global_optimizer_step,
               "amp_skipped_steps":amp_skipped,
               "grad_norm_before_clip":grad_norm_sum/grad_norm_count if grad_norm_count else None,
               "visible_fraction": valid / frames,
               "seconds": time.perf_counter() - t0, "debug_max_batches": args.max_batches}
        if kpf4:
            rec.update(eligible_anchors=len(data),unique_seen=len(seen_ids),duplicate_anchors=duplicate_ids,
                       loaded_unique=len(set(loaded_order)),forwarded_unique=len(set(forwarded_order)),
                       optimizer_consumed_unique=len(optimizer_consumed),
                       supervised_frames=weighted_seen,padded_slots=seen*c["data"]["clip_len"]-frames,
                       lr_new=opt.param_groups[0]["lr"],
                       **{"lr_"+opt.param_groups[1]["name"]:opt.param_groups[1]["lr"]},
                       domain_anchors=dict(domain_counts),clip_length_hist=dict(clip_lengths),
                       search_gap_hist=dict(gap_counts),outside_crop=outside_crop,
                       geometry_invalid=geometry_invalid)
        if diag_n:
            rec.update(group_mass=(diag_mass / diag_n).tolist(), group_entropy=diag_entropy / diag_n)
        if diag_experts is not None:
            rec["expert_dispatch"] = diag_experts.tolist()
        rec.update({k: v / loss_counts[k] for k, v in loss_diags.items()})
        return rec
