"""CLI entry for training; component assembly is in train_script."""
import argparse


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True); p.add_argument("--variant", help="defaults to experiment YAML variant")
    p.add_argument("--config"); p.add_argument("--out", required=True); p.add_argument("--device", default="auto")
    p.add_argument("--backend", choices=["reference", "native"]); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int); p.add_argument("--batch-size", type=int); p.add_argument("--workers", type=int)
    p.add_argument("--nfe", type=int, help="evaluation NFE stored in the checkpoint config")
    p.add_argument("--save-every", type=int); p.add_argument("--codec"); p.add_argument("--prior-weights")
    p.add_argument("--resume"); p.add_argument("--cpu-threads", type=int, default=2)
    p.add_argument("--max-batches", type=int, default=0, help="DEBUG only")
    p.add_argument("--pair-audit-dir", help="completed v052 official paired-frame audit directory")
    return p


def run(args):
    from lib.train.train_script import run as run_script
    return run_script(args)


if __name__ == "__main__":
    run(parser().parse_args())
