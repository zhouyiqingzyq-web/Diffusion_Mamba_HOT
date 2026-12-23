"""Fast checks for experiment precedence; no image or GPU access."""
import unittest

from lib.config import ROOT, load, resolve_variant
from lib.train.run_training import parser as train_parser
from scripts.train_and_watch import parser as supervisor_parser


RECIPE = ROOT / "experiments/dmhst/hot2023/kpf4_v053.yaml"


class R3StartupTests(unittest.TestCase):
    def test_yaml_variant_and_batch_survive_cli_defaults(self):
        args = supervisor_parser().parse_args([
            "--manifest", "manifest.json", "--config", str(RECIPE),
            "--out", "run", "--train-device", "cuda:0", "--eval-device", "cuda:1"])
        self.assertIsNone(args.variant)
        self.assertIsNone(args.batch_size)
        self.assertIsNone(args.workers)
        self.assertIsNone(args.epochs)
        self.assertEqual(resolve_variant(args.config, args.variant), "KPF4")
        cfg = load(args.config, "KPF4", {"train.batch_size": args.batch_size})
        self.assertEqual(cfg["train"]["batch_size"], 8)
        self.assertEqual(cfg["train"]["grad_accum"], 2)
        self.assertEqual(cfg["data"]["clip_len"], 3)

    def test_explicit_variant_conflict_fails(self):
        with self.assertRaisesRegex(ValueError, "disagrees"):
            resolve_variant(RECIPE, "KP3")

    def test_direct_train_inherits_variant(self):
        args = train_parser().parse_args(["--manifest", "manifest.json",
                                          "--config", str(RECIPE), "--out", "run"])
        self.assertIsNone(args.variant)
        self.assertEqual(resolve_variant(args.config, args.variant), "KPF4")


if __name__ == "__main__":
    unittest.main()
