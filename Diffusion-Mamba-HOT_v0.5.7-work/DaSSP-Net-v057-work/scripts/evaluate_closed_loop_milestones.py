"""Evaluate selected closed-loop checkpoints as training produces them.

The first epoch is evaluated separately with frame diagnostics. This queue
waits for its complete result before using the same GPU for later milestones.
"""

import argparse
import fcntl
import json
import os
import subprocess
import time
from pathlib import Path

from summarize_spatiotemporal_epochs import read_epoch


PROJECT = Path(__file__).resolve().parents[1]
PYTHON = Path('/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python')
CONFIG = 'deep_all_multi_template_closed_loop_rgb_ep07_init_eff32_in8_acc4'
OUTPUT = PROJECT / 'output_multi_template_closed_loop_rgb_ep07_init_eff32_in8_acc4'
DATA = Path('/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/IMEC16Dataset/test')
ROOT = OUTPUT / 'epoch_eval_imec16' / 'seed0'
CHECKPOINTS = OUTPUT / 'checkpoints/train/vipt' / CONFIG


def announce(message):
    print(f'{time.strftime("%Y-%m-%d %H:%M:%S")} {message}', flush=True)


def validated(epoch, names):
    metric_file = ROOT / f'ep{epoch:04d}' / 'metrics.json'
    if not metric_file.is_file():
        return False
    try:
        read_epoch(metric_file, epoch, names, 0, CONFIG)
    except (ValueError, KeyError, OSError, json.JSONDecodeError):
        return False
    return True


def free_mib(gpu):
    output = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
        text=True)
    return int(output.splitlines()[gpu])


def wait_until_ready(epoch, names, gpu, minimum, poll):
    checkpoint = CHECKPOINTS / f'all_ViPTrack_ep{epoch:04d}.pth.tar'
    while True:
        if validated(epoch, names):
            return None
        if checkpoint.is_file() and checkpoint.stat().st_size > 500_000_000:
            try:
                if free_mib(gpu) >= minimum:
                    return checkpoint
            except (OSError, subprocess.CalledProcessError, IndexError, ValueError):
                pass
        time.sleep(poll)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', default='2,3,5,10,20')
    parser.add_argument('--gpu', type=int, default=1)
    parser.add_argument('--min-free-mib', type=int, default=6000)
    parser.add_argument('--poll-seconds', type=int, default=30)
    args = parser.parse_args()
    epochs = [int(item) for item in args.epochs.split(',')]
    if not epochs or len(set(epochs)) != len(epochs) or any(not 2 <= item <= 20 for item in epochs):
        parser.error('Epochs must be distinct integers from 2 through 20')
    if args.gpu < 0 or args.min_free_mib < 1 or args.poll_seconds < 1:
        parser.error('GPU and polling options must be positive')
    names = {path.name for path in DATA.iterdir() if path.is_dir()}
    if len(names) != 35:
        raise ValueError('Expected 35 IMEC16 sequences')
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / 'milestones.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        announce(f'Queued epochs {epochs} on GPU {args.gpu}')
        while not validated(1, names):
            time.sleep(args.poll_seconds)
        announce('Epoch 1 validated; milestone queue may use the GPU')
        for epoch in epochs:
            checkpoint = wait_until_ready(epoch, names, args.gpu,
                                          args.min_free_mib, args.poll_seconds)
            if checkpoint is None:
                announce(f'ep{epoch:04d} already validated')
                continue
            result = ROOT / f'ep{epoch:04d}'
            (result / 'predictions').mkdir(parents=True, exist_ok=True)
            environment = os.environ.copy()
            environment.update(CUDA_VISIBLE_DEVICES=str(args.gpu),
                               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                               MPLCONFIGDIR=f'/tmp/mpl_dassp_closed_loop_gpu{args.gpu}')
            command = [str(PYTHON), '-u', 'tracking/test_hsi_mgpus_all.py',
                       '--yaml_name', CONFIG, '--dataset_name', 'IMEC16',
                       '--data_path', str(DATA), '--model_path', str(checkpoint),
                       '--mode', 'sequential', '--threads', '1', '--num_gpus', '1',
                       '--head_policy', 'generated', '--sample_ensemble', '1',
                       '--seed', '0', '--record_frame_diagnostics',
                       '--result_dir', str(result / 'predictions'),
                       '--metrics_file', str(result / 'metrics.json')]
            with (result / 'stdout.log').open('w') as stream:
                process = subprocess.Popen(command, cwd=PROJECT, env=environment,
                                           stdout=stream, stderr=subprocess.STDOUT)
                announce(f'Started ep{epoch:04d}, PID {process.pid}')
                code = process.wait()
            if code != 0 or not validated(epoch, names):
                raise RuntimeError(f'ep{epoch:04d} failed validation; see {result / "stdout.log"}')
            announce(f'Validated ep{epoch:04d}')
            subprocess.run([str(PYTHON), 'scripts/summarize_spatiotemporal_epochs.py',
                            '--root', str(OUTPUT / 'epoch_eval_imec16'),
                            '--data-dir', str(DATA), '--seed', '0',
                            '--config', CONFIG], cwd=PROJECT, check=True)
        announce('All selected milestones validated')


if __name__ == '__main__':
    main()
