"""KPF4 crop and HSI transformations; labels stay out of model inputs."""
import numpy as np
import torch

from lib.data import decode_paired, crop, crop_falsecolor, to_crop, crop_spec_kpf4
from lib.data.processing import spatial_padding_mask


class KPF4Processing:
    def __init__(self, cfg):
        self.cfg = cfg

    def template(self, sequence, index):
        cube, fc, mask, meta = decode_paired(sequence, index)
        spec = crop_spec_kpf4(sequence["boxes"][index], self.cfg["template_factor"])
        return crop(cube, spec, self.cfg["template_size"]), crop_falsecolor(fc, spec, self.cfg["template_size"]), mask, meta

    def search(self, sequence, index, rng):
        cfg = self.cfg
        box = sequence["boxes"][index].copy()
        center = box[:2] + box[2:] / 2
        wh = box[2:] * np.exp(rng.normal(0, cfg["search_scale_jitter"], 2))
        center = center + np.sqrt(wh.prod()) * cfg["search_center_jitter"] * (rng.random_sample(2) - .5)
        jitter = np.r_[center - wh / 2, wh].astype(np.float32)
        spec = crop_spec_kpf4(jitter, cfg["search_factor"])
        cube, fc, mask, meta = decode_paired(sequence, index)
        raw = to_crop(box, spec)
        inside = bool((raw[:2] >= 0).all() and (raw[:2] < 1).all())
        representable = inside and bool((raw[2:] > 0).all() and (raw[2:] <= 1).all())
        padding = spatial_padding_mask(cube.shape[-2:], spec, cfg["search_size"])
        return dict(x=crop(cube, spec, cfg["search_size"]),
                    xfc=crop_falsecolor(fc, spec, cfg["search_size"]), xm=mask, xw=meta,
                    target=torch.from_numpy(raw), visible=torch.tensor(True),
                    center_in_crop=torch.tensor(inside), geom_representable=torch.tensor(representable),
                    spatial_padding=padding, crop_spec=torch.from_numpy(spec.copy()),
                    source_index=torch.tensor(index, dtype=torch.int64))


def transform_clip(template, searches, cfg, rng):
    """One flip and spectral gain per clip; physical band order is unchanged."""
    z, zfc, zm, zw = template
    gain = torch.from_numpy(np.exp(rng.normal(0, cfg.get("spectral_gain", 0), len(zm))).astype(np.float32))
    flip = bool(rng.random_sample() < cfg.get("flip_prob", 0))
    z = z * gain[:, None, None]
    if flip:
        z = z.flip(-1)
        zfc = zfc.flip(-1)
    for frame in searches:
        frame["x"] = frame["x"] * gain[:, None, None]
        if flip:
            frame["x"] = frame["x"].flip(-1)
            frame["xfc"] = frame["xfc"].flip(-1)
            frame["target"][0] = 1 - frame["target"][0]
            frame["spatial_padding"] = frame["spatial_padding"].flip(-1)
            center = frame["target"][:2]
            inside = bool(((center >= 0) & (center < 1)).all())
            size = frame["target"][2:]
            frame["center_in_crop"] = torch.tensor(inside)
            frame["geom_representable"] = torch.tensor(
                inside and bool(((size > 0) & (size <= 1)).all()))
        frame["x"] = frame["x"].masked_fill(~frame["xm"][:, None, None], 0)
    return z.masked_fill(~zm[:, None, None], 0), zfc, zm, zw, searches
