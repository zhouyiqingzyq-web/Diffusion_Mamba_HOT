"""Compatibility shim; canonical implementation under lib/."""
from lib.test.tracker import OnlineTracker, load_tracker, init_tracker, prepare_frame, track_sequence
from lib.test.evaluation.runner import run, parser
if __name__=="__main__": run(parser().parse_args())
