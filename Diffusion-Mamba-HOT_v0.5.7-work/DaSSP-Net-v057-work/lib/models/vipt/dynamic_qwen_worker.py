"""Persistent frozen-Qwen worker for the causal tracking adapter."""

import sys
import traceback
from multiprocessing.connection import Connection
from types import SimpleNamespace

import torch

from lib.models.vipt.dynamic_qwen import _QwenInferenceCore


def main():
    connection = Connection(int(sys.argv[1]))
    try:
        settings = connection.recv()
        cfg = SimpleNamespace(
            MODEL=SimpleNamespace(SEMANTIC=SimpleNamespace(**{
                key: settings[key] for key in (
                    'DYNAMIC_QWEN', 'QWEN_CODE', 'QWEN_MODEL',
                    'QWEN_DEVICE', 'CACHE_ROOT')})),
            DATA=SimpleNamespace(MEAN=settings['MEAN'], STD=settings['STD']))
        core = _QwenInferenceCore(cfg)
        connection.send('ready')
        while True:
            payload, sources = connection.recv()
            arrays = tuple(torch.from_numpy(value) for value in payload)
            result = core.observe(*arrays, sources)
            connection.send(tuple(value.numpy() for value in result))
    except EOFError:
        pass
    except BaseException:
        message = traceback.format_exc()
        try:
            connection.send(message)
        except (BrokenPipeError, EOFError, OSError):
            pass
        print(message, file=sys.stderr, flush=True)
        raise
    finally:
        connection.close()


if __name__ == '__main__':
    main()
