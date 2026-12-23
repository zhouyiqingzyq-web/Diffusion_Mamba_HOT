"""Regenerate result plots from completed saved evaluation metrics."""
import argparse
from pathlib import Path
from lib.test.analysis.plot_results import plot_evaluation


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--epoch", type=int)
    group.add_argument("--all-complete", action="store_true")
    a = p.parse_args()
    root = Path(a.run) / "evaluation"
    candidates = sorted(root.glob("epoch_*")) if a.all_complete else [root / f"epoch_{a.epoch:03d}"]
    for directory in candidates:
        if not (directory / ".complete.json").is_file():
            if not a.all_complete: raise FileNotFoundError(directory / ".complete.json")
            continue
        plot_evaluation(directory)
        print(directory)


if __name__ == "__main__": main()
