"""Production paired decode, homogeneous batching, and shared crop contracts."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from PIL import Image

from lib.data import load_manifest, decode_paired, crop_falsecolor, crop_spec_kpf4
from lib.train.data.kpf4_sampler import DomainBatchSampler


class V052DataTests(unittest.TestCase):
    def test_native_uint16_rgb_pair_and_wrong_id(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "training/HSI-VIS/one"
            fc = root / "training/HSI-VIS-FalseColor/one"
            raw.mkdir(parents=True)
            fc.mkdir(parents=True)
            mosaic = np.arange(16, dtype=np.uint16).reshape(4, 4) + 4095
            Image.fromarray(mosaic).save(raw / "0001.png")
            cv2.imwrite(str(fc / "0001.jpg"), np.full((1, 1, 3), (17, 29, 223), np.uint8))
            (raw / "groundtruth_rect.txt").write_text("0,0,1,1\n")
            seq = {"id": "one", "split": "train", "domain": "VIS", "layout": "mosaic",
                   "mosaic_shape": [4, 4], "band_order": [[r, c] for r in range(4) for c in range(4)],
                   "value_scale": 65535, "frames_glob": "training/HSI-VIS/one/*.png",
                   "gt": "training/HSI-VIS/one/groundtruth_rect.txt",
                   "fc_root": "training/HSI-VIS-FalseColor/one", "paired_fc_required": True}
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"root": ".", "sequences": [seq]}))
            loaded = load_manifest(manifest, "train")[0]
            cube, rgb, mask, meta = decode_paired(loaded, 0)
            self.assertEqual(tuple(cube.shape), (16, 1, 1))
            self.assertEqual(tuple(rgb.shape), (3, 1, 1))
            self.assertTrue(torch.equal(cube[:, 0, 0] * 65535, torch.from_numpy(mosaic.flatten()).float()))
            self.assertGreater(float(rgb[0, 0, 0]), float(rgb[2, 0, 0]))
            self.assertTrue(bool(mask.all()))
            self.assertTrue(bool((meta[:, 1] == 0).all()))
            (fc / "0001.jpg").rename(fc / "0002.jpg")
            with self.assertRaisesRegex(ValueError, "frame IDs differ"):
                load_manifest(manifest, "train")

    def test_full_coverage_domain_tail_and_seed(self):
        ds = SimpleNamespace(pairs=[(0, i) for i in range(5)] +
                                   [(1, i) for i in range(3)] + [(2, 0)],
                             seqs=[{"domain": "VIS"}, {"domain": "NIR"}, {"domain": "RedNIR"}])
        sampler = DomainBatchSampler(ds, 2, 7)
        batches = list(sampler)
        self.assertEqual(len(batches), 6)
        self.assertEqual(batches, list(DomainBatchSampler(ds, 2, 7)))
        self.assertEqual(sorted(i for batch in batches for i in batch), list(range(9)))
        for batch in batches:
            self.assertEqual(len({ds.seqs[ds.pairs[i][0]]["domain"] for i in batch}), 1)

    def test_falsecolor_crop_uses_same_geometry_and_zero_padding(self):
        fc = torch.ones(3, 7, 11)
        spec = crop_spec_kpf4([0, 0, 2, 2], 4)
        output = crop_falsecolor(fc, spec, 16)
        self.assertEqual(tuple(output.shape), (3, 16, 16))
        self.assertTrue(torch.equal(output[:, 0, 0], torch.zeros(3)))
        self.assertTrue(torch.isfinite(output).all())


if __name__ == "__main__":
    unittest.main()
