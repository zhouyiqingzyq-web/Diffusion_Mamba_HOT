"""Evaluate one immutable checkpoint in an isolated output directory."""
import argparse
import fcntl
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from lib.data import load_manifest
from lib.data.protocol import verify_protocol
from lib.utils.runtime import json_write
from scripts.watch_epochs import identity, validate_artifacts


def run(args):
    manifest = Path(args.manifest).resolve()
    checkpoint = Path(args.checkpoint).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    verify_protocol(manifest)
    sequences = load_manifest(manifest, "validation")
    dest = out / f"epoch_{args.epoch:03d}"
    with (out / ".eval_once.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if dest.exists():
            raise FileExistsError(dest)
        expected = identity(args, checkpoint, args.epoch)
        partial = Path(tempfile.mkdtemp(prefix=f".epoch_{args.epoch:03d}.partial-", dir=out))
        json_write(out / "status.json", {"state": "running", "epoch": args.epoch,
                                          "checkpoint_sha256": expected["checkpoint_sha256"],
                                          "partial": str(partial)})
        command = [sys.executable, "-m", "tracking.test", "--manifest", str(manifest),
                   "--checkpoint", str(checkpoint), "--out", str(partial),
                   "--split", "validation", "--device", args.device,
                   "--seed", str(args.seed), "--nfe", str(args.nfe),
                   "--cpu-threads", str(args.cpu_threads)]
        try:
            with (partial / "eval.log").open("w") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            if identity(args, checkpoint, args.epoch) != expected:
                raise ValueError("checkpoint or manifest changed during evaluation")
            result = validate_artifacts(partial, expected, sequences)
            json_write(partial / ".complete.json", expected)
            partial.rename(dest)
            summary = {"state": "succeeded", "epoch": args.epoch,
                       "output": str(dest), "checkpoint_sha256": expected["checkpoint_sha256"],
                       "AUC": result["metrics"]["AUC"],
                       "DP20": result["metrics"]["DP20"],
                       "sequences_scored": len(result["sequences"]),
                       "sequences_skipped": len(result["skipped"])}
            json_write(out / "status.json", summary)
            print(json.dumps(summary), flush=True)
        except BaseException as error:
            json_write(out / "status.json", {"state": "failed", "epoch": args.epoch,
                                              "error": str(error), "partial": str(partial)})
            raise


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "checkpoint", "out", "device"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--epoch", type=int, required=True)
    p.add_argument("--variant", default="KPF3")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--nfe", type=int, default=4)
    p.add_argument("--cpu-threads", type=int, default=2)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
