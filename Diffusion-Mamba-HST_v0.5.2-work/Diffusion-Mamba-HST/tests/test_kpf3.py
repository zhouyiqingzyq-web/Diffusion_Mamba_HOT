"""KPF3 structural, conditioning and causal checks on the reference backend."""
import copy
import tempfile
import unittest
from pathlib import Path

import torch

from lib.config import load
from lib.models import make_model
from lib.models.dmhst.decoders.conditional import spatial_order
from lib.train.actors import DMHSTActor
from lib.test.tracker.dmhst import clip_box_to_image
from lib.data.processing import spatial_padding_mask


def batch(b=1, bands=8, zsize=16, xsize=32):
    mask = torch.ones(b, bands, dtype=torch.bool)
    wave = torch.stack((torch.linspace(0, 1, bands).expand(b, -1),
                        torch.zeros(b, bands)), -1)
    return dict(z=torch.rand(b, bands, zsize, zsize),
                x=torch.rand(b, bands, xsize, xsize), zm=mask.clone(), xm=mask.clone(),
                zw=wave.clone(), xw=wave.clone(), hist=torch.zeros(b, 4, 4),
                hm=torch.zeros(b, 4, dtype=torch.bool))


class KPF3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.cfg = load("experiments/debug/kpf3_smoke.yaml", "KPF3")

    def test_full_grid_and_band_mask(self):
        model = make_model(self.cfg).eval()
        b = batch(bands=8, zsize=128, xsize=256)
        b["zm"][:, 5:] = False
        b["xm"][:, 5:] = False
        good = model.context(b)
        self.assertEqual(tuple(good["feat"].shape), (1, 256, 128))
        self.assertEqual(tuple(good["template"].shape), (1, 64, 128))
        self.assertEqual(tuple(good["groups"].shape), (1, 4, 256, 128))
        self.assertEqual(tuple(good["tokens"].shape), (1, 4, 128))
        self.assertEqual(tuple(good["memory"].shape), (1, 84, 128))
        b["z"][:, 5:] = float("nan")
        b["x"][:, 5:] = float("nan")
        changed = model.context(b)
        self.assertTrue(torch.allclose(good["feat"], changed["feat"], atol=1e-6))
        self.assertTrue(torch.isfinite(changed["memory"]).all())

    def test_cache_and_all_parameter_gradients(self):
        model = make_model(self.cfg).eval()
        b = batch()
        cached = model.encode_template(b["z"], b["zm"], b["zw"])
        direct = model.context(b)
        b["template_cache"] = cached
        reused = model.context(b)
        self.assertTrue(torch.allclose(direct["feat"], reused["feat"], atol=1e-6))
        noise = torch.randn(1, 4, 5)
        timestep = torch.tensor([7])
        y1, _ = model.denoise(noise, timestep, reused)
        model.c["decoder_condition_cache"] = False
        uncached = model.context(b)
        y2, _ = model.denoise(noise, timestep, uncached)
        self.assertTrue(torch.allclose(y1, y2, atol=1e-6))
        self.assertEqual(tuple(y1.shape), (1, 4, 5))
        self.assertTrue((y1.abs() <= 1).all())
        y1.square().mean().backward()
        missing = [name for name, p in model.named_parameters() if p.grad is None]
        self.assertEqual(missing, [])

    def test_temporal_causality_and_actor(self):
        model = make_model(self.cfg)
        first = batch()
        first["x"].requires_grad_()
        ctx1 = model.context(first)
        second = batch()
        second["visual_state"] = ctx1["next_state"]
        second["visual_valid"] = torch.ones(1, dtype=torch.bool)
        ctx2 = model.context(second)
        y, _ = model.denoise(torch.randn(1, 4, 5), torch.tensor([3]), ctx2)
        y.square().mean().backward()
        self.assertIsNotNone(first["x"].grad)
        self.assertGreater(first["x"].grad.abs().sum().item(), 0)
        self.assertEqual(ctx2["next_state"].ssm.dtype, torch.float32)
        clip = batch()
        clip = {k: v[:, None].expand(-1, 3, *v.shape[1:]).clone() for k, v in clip.items()}
        clip["target"] = torch.tensor([[[.5, .5, .2, .2]] * 3])
        clip["visible"] = torch.ones(1, 3, dtype=torch.bool)
        loss, _ = DMHSTActor(model)(clip)
        self.assertTrue(torch.isfinite(loss))

    def test_configuration_and_spatial_order(self):
        self.assertEqual(load("experiments/dmhst/hot2023/kpf3.yaml", "KPF3")["model"]["cross_depth"], 4)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "bad.yaml"
            path.write_text("variant: KPF3\nmodel:\n  fictitious_key: 1\n")
            with self.assertRaisesRegex(ValueError, "unknown KPF3"):
                load(path, "KPF3")
        for axis in ("row", "column"):
            order = spatial_order(3, 4, axis, torch.device("cpu"))
            self.assertTrue(torch.equal(torch.arange(12)[order][order.argsort()], torch.arange(12)))
        bad = batch()
        bad["xm"].zero_()
        with self.assertRaisesRegex(ValueError, "empty physical band"):
            make_model(self.cfg).context(bad)
        bounded = clip_box_to_image([1e20, -1e20, 1e20, 1e20], (240, 320))
        self.assertTrue(torch.isfinite(torch.as_tensor(bounded)).all())
        self.assertGreaterEqual(bounded[0], 0)
        self.assertLessEqual(bounded[0] + bounded[2], 320)
        self.assertGreaterEqual(bounded[1], 0)
        self.assertLessEqual(bounded[1] + bounded[3], 240)
        spatial = spatial_padding_mask((16, 16), (-8, -8, 32), 32)
        self.assertEqual(tuple(spatial.shape), (32, 32))
        self.assertTrue(bool(spatial[0, 0]))
        self.assertFalse(bool(spatial[15, 15]))


if __name__ == "__main__":
    unittest.main()
