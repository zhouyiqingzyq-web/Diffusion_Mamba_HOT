"""Contract checks for deterministic GT-jitter training crops."""
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

from lib.config import load
from lib.train.data import ClipDataset
from lib.train.data import processing as train_processing
from scripts.make_toy import make


class PipelineV044(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.manifest = make(self.tmp.name, official=True)
        self.cfg = load("configs/hot2023_gt_jitter_v044.yaml", "KP3")["data"]
        self.cfg.update(max_bands=8, template_size=16, search_size=32)

    def test_same_epoch_is_independent_of_worker_count(self):
        data = ClipDataset(self.manifest, "train", self.cfg)
        data.set_epoch_seed(101)
        zero = list(DataLoader(data, batch_size=2, num_workers=0))
        many = list(DataLoader(data, batch_size=2, num_workers=2))
        self.assertEqual(len(zero), len(many))
        for a, b in zip(zero, many):
            self.assertEqual(set(a), set(b))
            for key in a:
                self.assertTrue(torch.equal(a[key], b[key]), key)
        self.assertEqual(len(data), 6)
        self.assertEqual(sum(len(batch["x"]) for batch in zero), len(data))

    def test_causal_and_crops_change_between_epochs(self):
        data = ClipDataset(self.manifest, "train", self.cfg)
        data.set_epoch_seed(42)
        first = data[2]
        si, zidx, search = data.indices(2, data.sample_rng(2))
        self.assertEqual(len(search), len(set(search)))
        self.assertEqual(search, sorted(search))
        self.assertLess(zidx, search[0])
        self.assertEqual(first["x"].shape[:2], (3, 8))
        self.assertEqual(first["target"].shape, (3, 4))
        self.assertEqual(first["xm"].dtype, torch.bool)
        self.assertTrue(torch.isfinite(first["x"]).all())
        self.assertTrue(torch.equal(first["x"][:, 7], torch.zeros_like(first["x"][:, 7])))
        data.set_epoch_seed(43)
        second = data[2]
        self.assertFalse(torch.equal(first["target"], second["target"]))

    def test_unknown_crop_mode_fails_closed(self):
        self.cfg["search_crop_mode"] = "bad"
        data = ClipDataset(self.manifest, "train", self.cfg)
        with self.assertRaisesRegex(ValueError, "search_crop_mode"):
            data[0]

    def test_clip_template_decodes_once_without_frame_aliasing(self):
        data = ClipDataset(self.manifest, "train", self.cfg)
        data.set_epoch_seed(101)
        real_decode = train_processing.decode
        calls = []
        def counted(sequence, index, bands):
            calls.append(index)
            return real_decode(sequence, index, bands)
        with patch.object(train_processing, "decode", counted):
            item = data[2]
        self.assertEqual(len(calls), self.cfg["clip_len"] + 1)
        self.assertTrue(torch.equal(item["z"][0], item["z"][1]))
        self.assertTrue(torch.equal(item["z"][1], item["z"][2]))
        original = item["z"][1].clone()
        item["z"][0, 0, 0, 0] += 1
        self.assertTrue(torch.equal(item["z"][1], original))


if __name__ == "__main__":
    unittest.main()
