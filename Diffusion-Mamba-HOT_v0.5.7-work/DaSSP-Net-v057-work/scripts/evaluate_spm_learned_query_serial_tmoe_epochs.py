"""Evaluate each available serial-TMoE checkpoint on IMEC16 in its own process."""

import argparse
import fcntl
import os
import re
import subprocess
import sys
import time
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
PYTHON = Path('/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python')
CONFIG = 'deep_all_spm_learned_query_serial_tmoe_vipt_init_1t4s_in8_noacc'
OUTPUT = PROJECT / 'output' / 'output_spm_learned_query_serial_tmoe_vipt_init_1t4s_in8_noacc'
CHECKPOINTS = OUTPUT / 'checkpoints' / 'train' / 'vipt' / CONFIG
DATA = Path('/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/IMEC16Dataset/test')
ROOT = OUTPUT / 'epoch_eval_imec16'
RUN = ROOT / 'seed0'
SUMMARY = PROJECT / 'scripts' / 'summarize_spatiotemporal_epochs.py'
CHECKPOINT_PATTERN = re.compile(r'all_ViPTrack_ep(\d{4})\.pth\.tar')


def announce(message):
    print(f'{time.strftime("%Y-%m-%d %H:%M:%S")} {message}', flush=True)


def free_memory_mib():
    raw = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
        text=True)
    return [int(line.strip()) for line in raw.splitlines()]


def validate(epoch):
    return subprocess.run(
        [str(PYTHON), str(SUMMARY), '--root', str(ROOT),
         '--data-dir', str(DATA), '--seed', '0', '--config', CONFIG,
         '--require-epoch', str(epoch), '--validate-only'],
        cwd=PROJECT, capture_output=True, text=True)


def summarize():
    result = subprocess.run(
        [str(PYTHON), str(SUMMARY), '--root', str(ROOT),
         '--data-dir', str(DATA), '--seed', '0', '--config', CONFIG],
        cwd=PROJECT, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    announce(result.stdout.strip())


def launch(epoch, gpu):
    label = f'ep{epoch:04d}'
    directory = RUN / label
    (directory / 'predictions').mkdir(parents=True, exist_ok=True)
    log_path = RUN / 'logs' / f'{label}.stdout.log'
    log = log_path.open('w')
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
               MPLCONFIGDIR=f'/tmp/mpl_dassp_serial_tmoe_eval_gpu{gpu}')
    command = [str(PYTHON), '-u', 'tracking/test_hsi_mgpus_all.py',
               '--yaml_name', CONFIG, '--dataset_name', 'IMEC16',
               '--data_path', str(DATA), '--model_path',
               str(CHECKPOINTS / f'all_ViPTrack_{label}.pth.tar'),
               '--mode', 'sequential', '--threads', '1', '--num_gpus', '1',
               '--head_policy', 'generated', '--sample_ensemble', '1', '--seed', '0',
               '--result_dir', str(directory / 'predictions'),
               '--metrics_file', str(directory / 'metrics.json'),
               '--record_frame_diagnostics']
    try:
        process = subprocess.Popen(command, cwd=PROJECT, env=env,
                                   stdout=log, stderr=subprocess.STDOUT)
    except Exception:
        log.close()
        raise
    announce(f'Started {label} on GPU {gpu}, PID {process.pid}, log {log_path}')
    return process, log


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', default='0,1,2')
    parser.add_argument('--min-free-mib', type=int, default=5000)
    parser.add_argument('--poll-seconds', type=int, default=20)
    args = parser.parse_args()
    gpus = [int(item) for item in args.gpus.split(',')]
    free = free_memory_mib()
    if not gpus or len(gpus) != len(set(gpus)) or any(
            gpu < 0 or gpu >= len(free) for gpu in gpus):
        parser.error(f'GPU list must contain unique indices from 0 to {len(free) - 1}')
    if args.min_free_mib < 1 or args.poll_seconds < 1:
        parser.error('Memory threshold and polling interval must be positive')
    if len([path for path in DATA.iterdir() if path.is_dir()]) != 35:
        raise ValueError('Expected 35 IMEC16 test sequences')
    epochs = sorted(int(match.group(1)) for path in CHECKPOINTS.iterdir()
                    if (match := CHECKPOINT_PATTERN.fullmatch(path.name)) and
                    path.is_file() and path.stat().st_size > 400_000_000)
    if not epochs or epochs != list(range(1, max(epochs) + 1)):
        raise ValueError(f'Expected contiguous, complete checkpoints from epoch 1: {epochs}')
    # Start with the newest checkpoint so its inference protocol is checked first.
    order = [epochs[-1], *epochs[:-1]]
    (RUN / 'logs').mkdir(parents=True, exist_ok=True)
    with (RUN / 'scheduler.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (RUN / 'scheduler.pid').write_text(f'{os.getpid()}\n')
        pending = []
        for epoch in order:
            metric = RUN / f'ep{epoch:04d}' / 'metrics.json'
            if metric.exists() and validate(epoch).returncode == 0:
                announce(f'Already validated ep{epoch:04d}')
            else:
                pending.append(epoch)
        active = {}
        failures = {epoch: 0 for epoch in epochs}
        completed = len(epochs) - len(pending)
        announce(f'Queued {len(pending)} epochs from {epochs[0]} to {epochs[-1]}; '
                 f'one evaluator per free GPU; GPU free MiB {free}')
        if completed:
            summarize()
        while pending or active:
            for pid, (process, epoch, gpu, log) in list(active.items()):
                code = process.poll()
                if code is None:
                    continue
                log.close()
                del active[pid]
                checked = validate(epoch) if code == 0 else None
                if code == 0 and checked.returncode == 0:
                    completed += 1
                    announce(f'Validated ep{epoch:04d} on GPU {gpu}; '
                             f'{completed}/{len(epochs)} complete')
                    summarize()
                else:
                    failures[epoch] += 1
                    detail = (f'exit code {code}' if checked is None else
                              checked.stderr.strip() or checked.stdout.strip())
                    announce(f'Failed ep{epoch:04d} on GPU {gpu}: {detail}; '
                             f'see logs/ep{epoch:04d}.stdout.log')
                    if failures[epoch] >= 2:
                        raise RuntimeError(f'ep{epoch:04d} failed twice')
                    pending.insert(0, epoch)
            if pending:
                free = free_memory_mib()
                for gpu in gpus:
                    if (pending and gpu not in (item[2] for item in active.values())
                            and free[gpu] >= args.min_free_mib):
                        epoch = pending.pop(0)
                        process, log = launch(epoch, gpu)
                        active[process.pid] = (process, epoch, gpu, log)
            if pending or active:
                time.sleep(args.poll_seconds)
        announce(f'All {len(epochs)} available checkpoints evaluated and validated')


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        announce(f'Scheduler stopped: {error}')
        sys.exit(1)
