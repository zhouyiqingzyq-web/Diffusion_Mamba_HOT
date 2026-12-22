"""Compatibility shim; canonical implementation under lib/."""
from lib.models import make_model
from lib.train.trainers.trainer import run, parser
if __name__=="__main__": run(parser().parse_args())
