"""Golden cases for the two explicit OPE conventions."""
import unittest
from unittest.mock import patch

import numpy as np

from lib.test.evaluation.metrics import aggregate, ostrack_hot_scores, scores
from lib.test.tracker.dmhst import track_sequence
import torch


class V053MetricTests(unittest.TestCase):
    def test_paired_decode_timing_is_returned_separately(self):
        class FakeTracker:
            def __init__(self, *args): pass
            def initialize_paired(self, frame, box): return np.asarray(box)
            def track_paired(self, frame): return np.array([1., 1., 2., 2.]), 7., 3., 4
        sequence = {"paths": ["first", "second"],
                    "boxes": np.array([[0., 0., 2., 2.], [1., 1., 2., 2.]])}
        with patch("lib.test.tracker.dmhst.OnlineTracker", FakeTracker), \
             patch("lib.test.tracker.dmhst.decode_paired", return_value=object()) as decoder:
            pred, compute, forward, calls, peak, init_ms, io = track_sequence(
                None, sequence, {"sampling_protocol": "kpf4_causal_all_anchors"},
                torch.device("cpu"), 4, 0, 0, True, True)
        self.assertEqual(decoder.call_count, 2)
        self.assertEqual(pred.shape, (2, 4))
        self.assertEqual(compute, [7.])
        self.assertEqual(forward, [3.])
        self.assertEqual(calls, [4])
        self.assertIsNone(peak)
        self.assertGreaterEqual(io[0], 0.)
        self.assertGreaterEqual(init_ms, 0.)

    def test_perfect_and_strict_success_endpoint(self):
        box = np.array([[0., 0., 10., 10.]])
        for metric in (scores, ostrack_hot_scores):
            result = metric(box, box)
            self.assertEqual(result["frames"], 1)
            self.assertEqual(result["DP20"], 1.)
            self.assertEqual(result["success_curve"][0], 1.)
            self.assertEqual(result["success_curve"][-1], 0.)
            self.assertAlmostEqual(result["AUC"], 20 / 21)

    def test_twenty_pixel_precision_boundary(self):
        gt = np.array([[0., 0., 2., 2.], [0., 0., 2., 2.]])
        pred = np.array([[20., 0., 2., 2.], [20.001, 0., 2., 2.]])
        self.assertEqual(scores(pred, gt)["DP20"], .5)

    def test_reference_initialization_and_invalid_denominator(self):
        gt = np.array([[0., 0., 2., 2.], [0., 0., 0., 0.]])
        pred = np.array([[100., 100., 2., 2.], [1., 1., 2., 2.]])
        result = ostrack_hot_scores(pred, gt)
        self.assertEqual(result["frames"], 2)
        self.assertEqual(result["DP20"], .5)
        self.assertEqual(result["success_curve"][0], .5)

    def test_zero_prediction_and_empty_primary_selection(self):
        gt = np.array([[0., 0., 2., 2.], [0., 0., 2., 2.]])
        pred = np.array([[0., 0., 2., 2.], [0., 0., 0., 2.]])
        self.assertEqual(ostrack_hot_scores(pred, gt)["DP20"], 1.)
        with self.assertRaises(ValueError):
            scores(pred, gt, valid=[False, False])

    def test_reference_all_invalid_sequence_stays_finite(self):
        gt = np.array([[0., 0., 0., 0.], [0., 0., 0., 0.]])
        pred = np.array([[0., 0., 2., 2.], [1., 1., 2., 2.]])
        result = ostrack_hot_scores(pred, gt)
        self.assertEqual(result["frames"], 2)
        self.assertEqual(result["AUC"], 0.)
        self.assertEqual(result["DP20"], 0.)
        self.assertTrue(np.isfinite(result["mean_iou"]))

    def test_sequence_and_frame_weighted_aggregate(self):
        a = scores(np.array([[0., 0., 2., 2.]]), np.array([[0., 0., 2., 2.]]))
        b = scores(np.array([[100., 0., 2., 2.]] * 3), np.array([[0., 0., 2., 2.]] * 3))
        result = aggregate([a, b])
        self.assertEqual(result["sequences"], 2)
        self.assertEqual(result["frames"], 4)
        self.assertEqual(result["DP20"], .5)
        self.assertEqual(result["DP20_frame_weighted"], .25)


if __name__ == "__main__":
    unittest.main()
