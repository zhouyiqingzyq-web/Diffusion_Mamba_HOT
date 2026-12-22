"""Entrypoint: python -m tracking.train."""
# Allow both python -m tracking.<entry> and python tracking/<entry>.py.
if __package__ in (None,""):
    import sys
    from pathlib import Path
    # Remove script directory itself: tracking/profile.py must not shadow stdlib profile.
    script_dir=Path(__file__).resolve().parent
    sys.path[:]=[entry for entry in sys.path if Path(entry or ".").resolve()!=script_dir]
    sys.path.insert(0,str(script_dir.parent))
from lib.train.trainers.trainer import run, parser
if __name__=="__main__": run(parser().parse_args())
