"""Compatibility route for historical trainer imports."""
from lib.train.run_training import parser, run


if __name__ == "__main__":
    run(parser().parse_args())
