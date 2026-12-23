"""KPF4 coverage, geometry, pretrained loading and causal padded actor."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from lib.config import load
from lib.data import crop_spec_kpf4, from_crop, to_crop
from lib.models import make_model
from lib.models.dmhst.backbones.spectral_grouping import TemplateSpectralGroups
from lib.train.actors.kpf4 import KPF4Actor
from lib.train.data.kpf4_sampler import anchors, sample_indices, stable_seed
from lib.train.trainers.tracker_trainer import format_kpf4_progress


class KPF4PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.config = load("experiments/debug/kpf4_smoke.yaml", "KPF4",
                          {"model.ssm_backend": "reference"})

    def test_all_eligible_anchors_and_short_clips(self):
        sequence = {"id": "example", "valid": np.array([1, 1, 0, 1, 0, 0, 1, 0, 1], bool),
                    "paths": list(range(9))}
        self.assertEqual(anchors([sequence]), [(0, 1), (0, 3), (0, 6), (0, 8)])
        cfg = self.config["data"]
        for j in (1, 3, 6, 8):
            seed = stable_seed(0, 1, j, "indices")
            first = sample_indices(sequence, j, cfg, np.random.RandomState(seed))
            second = sample_indices(sequence, j, cfg, np.random.RandomState(seed))
            self.assertEqual(first, second)
            template, searches = first
            self.assertEqual(searches[-1], j)
            self.assertTrue(template < searches[0])
            self.assertEqual(searches, sorted(set(searches)))
            self.assertTrue(all(sequence["valid"][s] for s in searches))
        self.assertEqual(sample_indices(sequence, 1, cfg, np.random.RandomState(1))[1], [1])

    def test_fixed_three_real_search_frames(self):
        sequence = {"id": "example", "valid": np.array([1, 1, 0, 1, 0, 0, 1, 0, 1], bool)}
        cfg = dict(self.config["data"], sampling_protocol="kpf4_causal_fixed3")
        self.assertEqual(anchors([sequence], cfg), [(0, 6), (0, 8)])
        for _, anchor in anchors([sequence], cfg):
            template, searches = sample_indices(sequence, anchor, cfg, np.random.RandomState(7))
            self.assertEqual(len(searches), 3)
            self.assertEqual(searches, sorted(set(searches)))
            self.assertLess(template, searches[0])
        with self.assertRaisesRegex(ValueError, "fixed clip"):
            sample_indices(sequence, 3, cfg, np.random.RandomState(7))

    def test_readable_progress_uses_real_kpf4_metric_names(self):
        row = {"epoch": 1, "batches": 50, "batches_total": 4139,
               "fps_epoch": 30.25, "fps_window": 31.5,
               "data_time_s_mean": .022, "data_time_s_window": .019,
               "forward_time_s_window": .35, "backward_time_s_window": .27,
               "total_time_s_mean": .79, "eta_s": 3723,
               "loss_mean": 4.12345,
               "iou_final_window": .68,
               "lr": {"new": 1e-4, "vit_last4": 1e-5},
               "loss_components": {"loss_base": 1.2, "loss_final": 1.1,
                                   "final_giou": .2, "final_l1": .3,
                                   "final_focal": .4, "diff_loss": 1.5,
                                   "iou_base_argmax": .76, "iou_final_argmax": .72}}
        line = format_kpf4_progress(row)
        self.assertTrue(line.startswith("[train: 1, 50 / 4139] FPS: 30.2 (31.5)"))
        self.assertIn("DataTime: 0.022 (0.019)", line)
        self.assertIn("ForwardTime: 0.350", line)
        self.assertIn("BackwardTime: 0.270", line)
        self.assertIn("ETA: 01:02:03", line)
        self.assertIn("Loss/total: 4.12345", line)
        self.assertIn("Loss/giou: 0.20000", line)
        self.assertIn("IoU: 0.72000", line)
        self.assertIn("IoU/base: 0.76000", line)
        self.assertIn("IoU/final: 0.72000", line)
        self.assertIn("IoU/window: 0.68000", line)
        self.assertIn("LR/new: 1.000000e-04", line)
        self.assertIn("LR/vit: 1.000000e-05", line)

    def test_continuous_crop_roundtrip(self):
        boxes = ([.25, 2.3, 13.4, 9.7], [49.25, 70.125, 200.5, 5.25])
        for box in boxes:
            spec = crop_spec_kpf4(box, 4.0)
            self.assertEqual(spec[2], np.ceil(np.sqrt(box[2] * box[3]) * 4.0))
            self.assertLess(np.max(np.abs(from_crop(to_crop(box, spec), spec) - box)), 1e-4)

    def test_template_slots_ignore_search_pixels_and_use_missing_band_metadata(self):
        router = TemplateSpectralGroups(8, 4)
        z = torch.rand(1, 3, 4, 8)
        x = torch.rand(1, 3, 4, 8)
        zm = torch.tensor([[True, False, True]])
        xm = torch.tensor([[True, True, True]])
        zw = torch.tensor([[[0., 0.], [.5, 0.], [1., 0.]]])
        xw = zw.clone()
        first = router(z, x, zm, xm, zw, xw, 2, 2)[5]["template_assignment"]
        second = router(z, x * 13, zm, xm, zw, xw, 2, 2)[5]["template_assignment"]
        self.assertTrue(torch.equal(first, second))
        xw[:, 1, 0] = .8
        changed = router(z, x, zm, xm, zw, xw, 2, 2)[5]["template_assignment"]
        self.assertFalse(torch.equal(first[:, 1], changed[:, 1]))

    def test_outside_crop_has_no_fake_positive_or_geometry_support(self):
        actor = KPF4Actor(SimpleNamespace(c={"heat_sigma": 1.0}))
        batch = {"target": torch.tensor([[1.3, .5, .2, .2]]),
                 "center_in_crop": torch.tensor([False]),
                 "geom_representable": torch.tensor([False])}
        response, heat, _ = actor.response_target(batch, {"h": 2, "w": 2})
        self.assertEqual(float(heat.sum()), 0.)
        self.assertTrue(torch.equal(response[..., 0], -torch.ones_like(response[..., 0])))
        self.assertTrue(torch.equal(response[..., 1:], torch.zeros_like(response[..., 1:])))
        self.assertFalse(bool(actor.local_support(batch, {"h": 2, "w": 2}).any()))

    def test_pretrained_freeze_and_masked_actor(self):
        weight = Path("/data/zhouyiqing/.cache/torch/hub/checkpoints/mae_pretrain_vit_base.pth")
        if not weight.is_file():
            self.skipTest("local MAE weight absent")
        model = make_model(self.config, prior_path=str(weight))
        self.assertEqual(model.pretrain_report["mapped_tensors"], 150)
        self.assertFalse(any(p.requires_grad for p in model.conditioner.vit.blocks[:8].parameters()))
        self.assertTrue(all(p.requires_grad for p in model.conditioner.vit.blocks[8:].parameters()))
        b, t, c = 2, 3, 8
        masks = torch.ones(b, t, c, dtype=torch.bool)
        batch = dict(z=torch.rand(b, c, 16, 16, requires_grad=True), zm=torch.ones(b, c, dtype=torch.bool),
                     zfc=torch.rand(b, 3, 16, 16, requires_grad=True),
                     zw=torch.zeros(b, c, 2), x=torch.rand(b, t, c, 32, 32),
                     xfc=torch.rand(b, t, 3, 32, 32, requires_grad=True),
                     xm=masks, xw=torch.zeros(b, t, c, 2),
                     target=torch.tensor([[[.5, .5, .2, .2]] * t] * b),
                     center_in_crop=torch.ones(b, t, dtype=torch.bool),
                     geom_representable=torch.ones(b, t, dtype=torch.bool),
                     temporal_valid=torch.tensor([[1, 0, 0], [1, 1, 1]], dtype=torch.bool))
        loss, status = KPF4Actor(model)(batch)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(status["supervised_frames"], 4)
        loss.backward()
        for stage in model.conditioner.vit.spatial_spectral:
            for projection in (stage.q, stage.k, stage.v):
                self.assertGreater(float(projection.weight.grad.abs().sum()), 0)
        self.assertGreater(float(batch["z"].grad.abs().sum()), 0)
        self.assertGreater(float(batch["zfc"].grad.abs().sum()), 0)
        self.assertGreater(float(batch["xfc"].grad.abs().sum()), 0)
        self.assertGreater(float(model.base[1].weight.grad.abs().sum()), 0)


if __name__ == "__main__":
    unittest.main()
