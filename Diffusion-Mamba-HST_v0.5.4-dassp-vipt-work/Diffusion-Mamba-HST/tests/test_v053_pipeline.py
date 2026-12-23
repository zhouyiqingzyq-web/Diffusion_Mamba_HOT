"""Regression checks for the v0.5.3 crop and masked loss contracts."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from lib.data import crop, from_crop, to_crop
from lib.models.dmhst.tracker import Tracker
from lib.models.dmhst.decoders.diffusion import Diffusion
from lib.models.dmhst.layers.temporal import StreamingVisualSSM
from lib.train.actors.kpf4 import KPF4Actor
from lib.train.data.kpf4_processing import transform_clip
from lib.utils.box_ops import masked_mean, masked_mean_per_sample


class Readout:
    localization = "offset"
    decode_response = Tracker.decode_response

    def __init__(self):
        self.c = {"heat_sigma": 1.0}


class V053PipelineTests(unittest.TestCase):
    def test_response_loss_is_independent_of_microbatch_partition(self):
        torch.manual_seed(53)
        actor = KPF4Actor(Readout())
        response = (torch.randn(3, 16 * 16, 5) * .1).requires_grad_()
        batch = {"target": torch.tensor([[.5, .5, .2, .2],
                                           [.02, .5, .2, .2],
                                           [.7, .7, .1, .1]]),
                 "center_in_crop": torch.tensor([True, True, True]),
                 "geom_representable": torch.tensor([True, True, True])}
        ctx = {"h": 16, "w": 16}
        whole = actor._response_loss(response, batch, ctx)[0]
        chunks = []
        for indices in (slice(0, 2), slice(2, 3)):
            part = {key: value[indices] for key, value in batch.items()}
            chunks.append(actor._response_loss(response[indices], part, ctx)[0])
        accumulated = (chunks[0] * 2 + chunks[1]) / 3
        torch.testing.assert_close(whole, accumulated, atol=1e-6, rtol=0)
        grad_whole = torch.autograd.grad(whole, response, retain_graph=True)[0]
        grad_accumulated = torch.autograd.grad(accumulated, response)[0]
        torch.testing.assert_close(grad_whole, grad_accumulated, atol=1e-6, rtol=0)

    def test_visual_state_is_causal_and_resets(self):
        torch.manual_seed(53)
        module = StreamingVisualSSM({"dim": 8, "visual_tokens": 2, "heads": 2,
                                     "temporal_expand": 1, "temporal_d_state": 4,
                                     "temporal_d_conv": 3}).eval()
        first = torch.randn(1, 5, 8)
        second = torch.randn(1, 5, 8)
        with torch.no_grad():
            output, state = module(first)
            _, state_after = module(second, state, torch.ones(1, dtype=torch.bool))
            _, state_after_changed = module(second * 3, state, torch.ones(1, dtype=torch.bool))
            reset_output, reset_state = module(first, state_after, torch.zeros(1, dtype=torch.bool))
            fresh_output, fresh_state = module(first)
        self.assertFalse(torch.equal(state_after.tokens, state_after_changed.tokens))
        # Changing a future observation cannot retroactively change the first state.
        _, first_again = module(first)
        torch.testing.assert_close(first_again.tokens, state.tokens, atol=0, rtol=0)
        torch.testing.assert_close(reset_output, fresh_output, atol=0, rtol=0)
        for actual, expected in zip(reset_state, fresh_state):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_flip_recomputes_center_validity(self):
        z = torch.ones(1, 2, 2)
        template = (z, z.repeat(3, 1, 1), torch.ones(1, dtype=torch.bool), torch.zeros(1, 2))
        frame = {"x": z.clone(), "xfc": torch.ones(3, 2, 2),
                 "target": torch.tensor([0., .5, .2, .2]),
                 "xm": torch.ones(1, dtype=torch.bool),
                 "spatial_padding": torch.zeros(2, 2, dtype=torch.bool),
                 "center_in_crop": torch.tensor(True),
                 "geom_representable": torch.tensor(True)}
        _, _, _, _, frames = transform_clip(template, [frame],
            {"flip_prob": 1., "spectral_gain": 0.}, np.random.RandomState(0))
        self.assertEqual(float(frames[0]["target"][0]), 1.)
        self.assertFalse(bool(frames[0]["center_in_crop"]))
        self.assertFalse(bool(frames[0]["geom_representable"]))

    def test_masked_mean_ignores_nonfinite_invalid_values(self):
        x = torch.tensor([1., float("nan")], requires_grad=True)
        y = masked_mean(x, torch.tensor([True, False]))
        self.assertTrue(bool(torch.isfinite(y)))
        self.assertEqual(float(y), 1.)
        y.backward()
        self.assertEqual(float(x.grad[0]), 1.)
        self.assertEqual(float(x.grad[1]), 0.)
        empty = masked_mean(torch.tensor([2., float("nan")], requires_grad=True),
                            torch.tensor([False, False]))
        self.assertEqual(float(empty), 0.)

    def test_per_sample_masked_reduction_handles_unequal_support_and_nan(self):
        x = torch.tensor([[1., 3., float("nan")], [8., float("nan"), float("nan")]],
                         requires_grad=True)
        mask = torch.tensor([[True, True, False], [True, False, False]])
        value = masked_mean_per_sample(x, mask)
        self.assertEqual(float(value), 5.)
        value.backward()
        torch.testing.assert_close(x.grad, torch.tensor([[.25, .25, 0.], [.5, 0., 0.]]))

    def test_golden_response_and_inverse_geometry(self):
        spec = np.array([100., 50., 320.], np.float32)
        box = np.array([193., 133., 40., 20.], np.float32)
        normalized = to_crop(box, spec)
        np.testing.assert_allclose(normalized, [.353125, .290625, .125, .0625], atol=1e-7)
        actor = KPF4Actor(Readout())
        batch = {"target": torch.tensor(normalized[None]),
                 "center_in_crop": torch.tensor([True]),
                 "geom_representable": torch.tensor([True])}
        ctx = {"h": 16, "w": 16}
        target, heat, index = actor.response_target(batch, ctx)
        self.assertEqual(int(index.item()), 69)
        self.assertEqual(float(heat[0, 69]), 1.)
        torch.testing.assert_close(target[0, 69, 1:], torch.tensor([.15, .15, -.75, -.875]), atol=1e-6, rtol=0)
        decoded = actor.net.decode_response(target, ctx)[0, 69].detach().numpy()
        np.testing.assert_allclose(from_crop(decoded, spec), box, atol=1e-4)

    def test_ten_thousand_continuous_roundtrips(self):
        rng = np.random.RandomState(53)
        largest = 0.
        for _ in range(10000):
            side = float(rng.uniform(16, 1024))
            spec = np.array([rng.uniform(-100, 800), rng.uniform(-100, 800), side], np.float32)
            box = np.array([rng.uniform(-100, 800), rng.uniform(-100, 800),
                            rng.uniform(1, side), rng.uniform(1, side)], np.float32)
            largest = max(largest, float(np.max(np.abs(from_crop(to_crop(box, spec), spec) - box))))
        self.assertLessEqual(largest, 1e-3)

    def test_non_square_response_grid_readout(self):
        actor = KPF4Actor(Readout())
        box = torch.tensor([[.47, .63, .12, .08]])
        batch = {"target": box, "center_in_crop": torch.tensor([True]),
                 "geom_representable": torch.tensor([True])}
        ctx = {"h": 5, "w": 7}
        response, _, index = actor.response_target(batch, ctx)
        self.assertEqual(int(index), 3 * 7 + 3)
        decoded = actor.net.decode_response(response, ctx)[0, int(index)]
        torch.testing.assert_close(decoded, box[0], atol=1e-6, rtol=0)

    def test_pixel_center_ramp_matches_crop_geometry(self):
        h, w = 80, 100
        yy, xx = torch.meshgrid(torch.arange(h) + .5, torch.arange(w) + .5, indexing="ij")
        image = torch.stack([xx, yy])
        spec = np.array([17.25, 11.5, 32.], np.float32)
        output = crop(image, spec, 16)
        axis = (torch.arange(16) + .5) / 16
        expected_x = torch.as_tensor(spec[0]) + axis * spec[2]
        expected_y = torch.as_tensor(spec[1]) + axis * spec[2]
        torch.testing.assert_close(output[0], expected_x[None].expand(16, -1), atol=1e-5, rtol=0)
        torch.testing.assert_close(output[1], expected_y[:, None].expand(-1, 16), atol=1e-5, rtol=0)

    def test_diffusion_x0_oracle_four_step_contract(self):
        diffusion = Diffusion(1000)
        clean = torch.tensor([[[.25, -.5, .75]], [[-.3, .1, .8]]])
        noise = torch.tensor([[[.3, .8, -.2]], [[-.4, .2, .1]]])
        times = torch.tensor([0, 999], dtype=torch.long)
        noisy = diffusion.noise(clean, times, noise)
        alpha = diffusion.coeff(times, noisy)
        recovered = (noisy - (1 - alpha).sqrt() * noise) / alpha.sqrt()
        # At t=999 alpha is tiny, so float32 subtraction amplifies rounding.
        torch.testing.assert_close(recovered, clean, atol=1e-4, rtol=0)
        called = []
        def oracle(state, timestep):
            called.append(int(timestep[0]))
            return clean
        sampled = diffusion.sample(clean.shape, clean.device, oracle, 4,
                                   initial=torch.zeros_like(clean))
        self.assertEqual(called, diffusion.times(4))
        torch.testing.assert_close(sampled, clean, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
