"""Training crop construction; shared geometry lives in :mod:`lib.data.processing`."""
import numpy as np
import torch

from lib.data import decode, crop_spec, crop, to_crop, history_tensor


class HSITrackingProcessing:
    def __init__(self, cfg):
        self.cfg = cfg

    def prepare_template(self, sequence, template_index):
        c = self.cfg
        z, zm, zw = decode(sequence, template_index, c["max_bands"])
        z = crop(z, crop_spec(sequence["boxes"][template_index], c["template_factor"]), c["template_size"])
        return z, zm, zw

    def make_frame(self, sequence, search_index, template_index, rng=None, prepared_template=None):
        """Return the historical actor tensor contract for one causal search frame."""
        s = sequence
        j = search_index
        zidx = template_index
        c = self.cfg
        if rng is None: rng = np.random
        past = np.flatnonzero(s["valid"][:j])
        mode = c.get("search_crop_mode", "past_gt")
        if mode == "past_gt":
            # Preserve the legacy random draw order and arithmetic exactly.
            pidx = int(past[-1]); prev = s["boxes"][pidx].copy()
            prev[:2] += rng.normal(0, c["center_jitter"], 2) * prev[2:]
            prev[2:] *= np.exp(rng.normal(0, c["scale_jitter"], 2))
        elif mode == "gt_jitter":
            prev = s["boxes"][j].copy()
            # Log-scale Gaussian size and area-scaled uniform center jitter.
            center = prev[:2] + prev[2:] / 2
            prev[2:] *= np.exp(rng.normal(0, c["search_scale_jitter"], 2))
            shift = (rng.rand(2) - .5) * c["search_center_jitter"] * float(np.sqrt(prev[2] * prev[3]))
            prev[:2] = center + shift - prev[2:] / 2
        else:
            raise ValueError(f"unknown search_crop_mode: {mode}")
        spec = crop_spec(prev, c["search_factor"]); target = to_crop(s["boxes"][j], spec)
        # Keep the legacy representability rule for both modes; diagnostics audit exclusions.
        visible = bool((target[:2] >= 0).all() and (target[:2] < 1).all() and (target[2:] <= 1).all())
        if prepared_template is None:
            z, zm, zw = decode(s, zidx, c["max_bands"])
        else:
            z, zm, zw = prepared_template
        x, xm, xw = decode(s, j, c["max_bands"])
        hist = s["boxes"][past[-c["history"]:]].copy()
        hist[:, :2] += rng.normal(0, c["center_jitter"], hist[:, :2].shape) * hist[:, 2:]
        hist[:, 2:] *= np.exp(rng.normal(0, c["scale_jitter"], hist[:, 2:].shape))
        h, hm = history_tensor(hist, spec, c["history"])
        return dict(z=(z if prepared_template is not None else crop(z, crop_spec(s["boxes"][zidx], c["template_factor"]), c["template_size"])),
                    x=crop(x, spec, c["search_size"]), zm=zm, xm=xm, zw=zw, xw=xw,
                    hist=h, hm=hm, target=torch.from_numpy(target.clip(0, 1)), visible=torch.tensor(visible))
