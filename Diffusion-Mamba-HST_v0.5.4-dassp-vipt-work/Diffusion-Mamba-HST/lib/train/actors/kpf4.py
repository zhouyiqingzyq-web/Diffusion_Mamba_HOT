"""KPF4 supervised residual response, variable causal clips and masked state."""
import torch
import torch.nn.functional as F

from lib.models.dmhst.layers.temporal import Cache
from lib.utils.box_ops import grid_xy, giou_xywh, iou_xywh, masked_mean_per_sample
from .dmhst import DMHSTActor


class KPF4Actor(DMHSTActor):
    MODEL_KEYS = ("z", "x", "zfc", "xfc", "zm", "xm", "zw", "xw")

    def local_support(self, batch, ctx):
        grid = grid_xy(ctx["h"], ctx["w"], batch["target"].device)
        delta = (batch["target"][:, None, :2] - grid) * grid.new_tensor([ctx["w"], ctx["h"]])
        return (delta.abs().amax(-1) <= 1) & batch["geom_representable"][:, None]

    def response_target(self, batch, ctx):
        box = batch["target"]
        h, w = ctx["h"], ctx["w"]
        grid = grid_xy(h, w, box.device)
        active = batch["center_in_crop"]
        heat = torch.exp(-((grid - box[:, None, :2]).square().sum(-1)) /
                         (2 * (self.net.c["heat_sigma"] / w) ** 2)) * active[:, None]
        index = ((grid - box[:, None, :2]).square().sum(-1)).argmin(1)
        heat = heat.scatter(1, index[:, None], active[:, None].to(heat))
        offset = ((box[:, None, :2] - grid) * box.new_tensor([w, h])).clamp(-1, 1)
        field = torch.cat((offset, box[:, None, 2:].expand(-1, h * w, -1) * 2 - 1), -1)
        field = field.masked_fill(~self.local_support(batch, ctx)[..., None], 0)
        return torch.cat((heat[..., None] * 2 - 1, field), -1), heat, index

    def _response_loss(self, response, batch, ctx):
        _, heat, _ = self.response_target(batch, ctx)
        logits = response[..., 0].float() * 8
        prob = logits.sigmoid()
        positive = heat.eq(1)
        focal = -((1 - prob).square() * F.logsigmoid(logits) * positive +
                  (1 - heat).pow(4) * prob.square() * F.logsigmoid(-logits) * (~positive))
        focal_positive = torch.where(positive,focal,torch.zeros_like(focal)).sum(1) / positive.sum(1).clamp_min(1)
        focal_negative = torch.where(~positive,focal,torch.zeros_like(focal)).sum(1) / (~positive).sum(1).clamp_min(1)
        focal_loss = (focal_positive + focal_negative).mean()
        box = self.net.decode_response(response, ctx)
        support = self.local_support(batch, ctx)
        l1 = 5 * masked_mean_per_sample((box - batch["target"][:, None]).abs(), support)
        giou = 2 * masked_mean_per_sample(1 - giou_xywh(box, batch["target"][:, None]), support)
        return focal_loss + l1 + giou, (focal_loss, l1, giou)

    def loss_frame(self, batch, ctx):
        truth, heat, _ = self.response_target(batch, ctx)
        clean = (truth - ctx["base"].detach()) / 2
        eps = torch.randn_like(clean)
        timestep = self.diffusion_steps(len(clean), clean.device)
        noisy = self.net.diff.noise(clean, timestep, eps)
        raw, _ = self.net.denoise(noisy, timestep, ctx)
        pred = self.net.clean_from_raw(raw, noisy, timestep)
        base_loss, base_parts = self._response_loss(ctx["base"], batch, ctx)
        final = self.net.full_state(pred, ctx)
        final_loss, final_parts = self._response_loss(final, batch, ctx)
        err = (raw.float() - clean.float()).square()
        support = self.local_support(batch, ctx)
        geometry_valid = batch["geom_representable"][:, None]
        diff_heat = masked_mean_per_sample(err[..., 0], heat) + masked_mean_per_sample(err[..., 0], 1 - heat)
        diff_geometry = masked_mean_per_sample(err[..., 1:], support)
        diff_background = masked_mean_per_sample(err[..., 1:], geometry_valid & ~support)
        diff = diff_heat + diff_geometry + .1 * diff_background
        spectral = self.net.c.get("router_weight", 0) * ctx["aux"]
        total = base_loss + final_loss + self.net.c["diff_weight"] * diff + spectral
        ctx["stats"].update(loss_base=base_loss.detach(), loss_final=final_loss.detach(),
                            base_focal=base_parts[0].detach(), base_l1=base_parts[1].detach(),
                            base_giou=base_parts[2].detach(), final_focal=final_parts[0].detach(),
                            final_l1=final_parts[1].detach(), final_giou=final_parts[2].detach(),
                            diff_loss=diff.detach(), diff_heat=diff_heat.detach(),
                            diff_geometry=diff_geometry.detach(), diff_background=diff_background.detach(),
                            spectral_aux=spectral.detach(), diff_timestep=timestep.float().mean().detach())
        with torch.no_grad():
            rows = torch.arange(len(final), device=final.device)
            for name, response in (("base", ctx["base"]), ("final", final)):
                index = response[..., 0].argmax(1)
                picked = self.net.decode_response(response, ctx)[rows, index]
                valid = batch["geom_representable"]
                if bool(valid.any()):
                    ctx["stats"][f"iou_{name}_argmax"] = iou_xywh(picked[valid], batch["target"][valid]).mean()
        return total

    def __call__(self, batch):
        if batch["x"].ndim != 5 or "temporal_valid" not in batch:
            raise ValueError("KPF4 requires explicit B,T clip and temporal_valid")
        valid = batch["temporal_valid"]
        if not bool(valid[:, 0].all()) or not bool(valid.any(1).all()):
            raise ValueError("each clip needs at least one real search")
        state = None
        frame_stats = []
        weighted_losses = []
        total_frames = 0
        for t in range(valid.shape[1]):
            ids = valid[:, t].nonzero(as_tuple=True)[0]
            if not len(ids):
                continue
            frame = {key: batch[key].index_select(0, ids) if key in ("z", "zfc", "zm", "zw")
                     else batch[key][:, t].index_select(0, ids) for key in self.MODEL_KEYS}
            if state is not None:
                frame["visual_state"] = Cache(*(part.index_select(0, ids) for part in state))
                frame["visual_valid"] = torch.ones(len(ids), dtype=torch.bool, device=ids.device)
            ctx = self.net.context(frame)
            labels = {key: batch[key][:, t].index_select(0, ids)
                      for key in ("target", "center_in_crop", "geom_representable")}
            loss = self.loss_frame(labels, ctx)
            ctx["stats"]["active_count"] = len(ids)
            weighted_losses.append(loss * len(ids))
            total_frames += len(ids)
            frame_stats.append(ctx["stats"])
            if state is None:
                state = ctx["next_state"]
            else:
                state = Cache(*(old.index_copy(0, ids, new)
                                for old, new in zip(state, ctx["next_state"])))
        total = torch.stack(weighted_losses).sum() / total_frames
        self.last_stats = frame_stats
        return total, {"loss": total.detach(), "frames": frame_stats,
                       "supervised_frames": total_frames}
