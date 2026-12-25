"""Evaluate each integrated-TMoE checkpoint independently on IMEC16 test.

Discover checkpoints while training continues. Launch one process per epoch,
using live free GPU memory and per-GPU concurrency limits. Validate all 35
sequences before recording an epoch in the shared summary.
"""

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
CONFIG = 'deep_all_spm_learned_query_tmoe_in_trainable_vit_vipt_init_1t4s_in8_noacc'
OUTPUT = PROJECT / 'output' / 'output_spm_learned_query_tmoe_in_trainable_vit_vipt_init_1t4s_in8_noacc'
CHECKPOINTS = OUTPUT / 'checkpoints' / 'train' / 'vipt' / CONFIG
DATA = Path('/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/IMEC16Dataset/test')
ROOT = OUTPUT / 'epoch_eval_imec16'
RUN = ROOT / 'seed0'
SUMMARY = PROJECT / 'scripts' / 'summarize_spatiotemporal_epochs.py'
PATTERN = re.compile(r'all_ViPTrack_ep(\d{4})\.pth\.tar')


def announce(message):
    print(f'{time.strftime("%Y-%m-%d %H:%M:%S")} {message}', flush=True)


def free_memory_mib():
    raw = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
        text=True)
    return [int(line.strip()) for line in raw.splitlines()]


def complete_checkpoints(max_epoch, min_age_seconds):
    now = time.time()
    epochs = set()
    for path in CHECKPOINTS.glob('all_ViPTrack_ep*.pth.tar'):
        match = PATTERN.fullmatch(path.name)
        if not match or not 1 <= (epoch := int(match.group(1))) <= max_epoch:
            continue
        stat = path.stat()
        # A complete checkpoint is about 1.8 GB. Avoid reading a file still
        # being written by the trainer at an epoch boundary.
        if stat.st_size >= 1_500_000_000 and now - stat.st_mtime >= min_age_seconds:
            epochs.add(epoch)
    return epochs


def validate(epoch):
    return subprocess.run(
        [str(PYTHON), str(SUMMARY), '--root', str(ROOT),
         '--data-dir', str(DATA), '--seed', '0', '--config', CONFIG,
         '--require-epoch', str(epoch), '--validate-only'],
        cwd=PROJECT, text=True, capture_output=True)


def summarize():
    result = subprocess.run(
        [str(PYTHON), str(SUMMARY), '--root', str(ROOT),
         '--data-dir', str(DATA), '--seed', '0', '--config', CONFIG],
        cwd=PROJECT, text=True, capture_output=True)
    if result.returncode:
        announce(f'Summary deferred: {result.stderr.strip() or result.stdout.strip()}')
    else:
        announce(result.stdout.strip())


def launch(epoch, gpu):
    label = f'ep{epoch:04d}'
    directory = RUN / label
    (directory / 'predictions').mkdir(parents=True, exist_ok=True)
    log_path = RUN / 'logs' / f'{label}.stdout.log'
    log = log_path.open('w')
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               NUMEXPR_NUM_THREADS='1',
               MPLCONFIGDIR=f'/tmp/mpl_dassp_integrated_eval_{label}')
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


def training_active():
    pid_file = OUTPUT / 'train_pipeline' / 'train.pid'
    try:
        pid = int(pid_file.read_text().strip())
        command = (Path('/proc') / str(pid) / 'cmdline').read_bytes()
        return b'run_training.py' in command and CONFIG.encode() in command
    except (OSError, ValueError):
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', default='3,2,1,0')
    parser.add_argument('--slots', default='3:4,2:2,1:2,0:1')
    parser.add_argument('--min-free-mib', type=int, default=3500,
                        help='Free memory retained after reserving each evaluator')
    parser.add_argument('--reserve-mib', type=int, default=3000,
                        help='Estimated memory for each newly launched evaluator')
    parser.add_argument('--poll-seconds', type=int, default=20)
    parser.add_argument('--min-checkpoint-age', type=int, default=45)
    parser.add_argument('--max-epoch', type=int, default=40)
    args = parser.parse_args()
    gpus = [int(part) for part in args.gpus.split(',')]
    slots = {int(gpu): int(count) for gpu, count in
             (item.split(':') for item in args.slots.split(','))}
    free = free_memory_mib()
    if (not gpus or len(gpus) != len(set(gpus)) or set(slots) != set(gpus)
            or any(gpu < 0 or gpu >= len(free) for gpu in gpus)
            or any(count < 1 for count in slots.values())
            or min(args.min_free_mib, args.reserve_mib, args.poll_seconds,
                   args.min_checkpoint_age, args.max_epoch) < 1):
        parser.error('Invalid GPU list, slots, memory threshold, poll, or epoch limit')
    if len([path for path in DATA.iterdir() if path.is_dir()]) != 35:
        raise ValueError('Expected 35 IMEC16 test sequences')
    RUN.joinpath('logs').mkdir(parents=True, exist_ok=True)
    with (RUN / 'scheduler.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (RUN / 'scheduler.pid').write_text(f'{os.getpid()}\n')
        announce(f'Starting IMEC16 epoch evaluations, GPUs {gpus}, slots {slots}, '
                 f'free MiB {free}')
        queued = set()
        completed = set()
        failed = set()
        active = {}
        attempts = {}
        idle_without_training = 0
        while True:
            for epoch in sorted(complete_checkpoints(
                    args.max_epoch, args.min_checkpoint_age), reverse=True):
                if epoch in queued or epoch in completed or epoch in failed or epoch in active:
                    continue
                metric = RUN / f'ep{epoch:04d}' / 'metrics.json'
                if metric.is_file() and validate(epoch).returncode == 0:
                    completed.add(epoch)
                    continue
                queued.add(epoch)
                announce(f'Queued ep{epoch:04d}')
            for epoch, (process, gpu, log) in list(active.items()):
                code = process.poll()
                if code is None:
                    continue
                log.close()
                del active[epoch]
                checked = validate(epoch) if code == 0 else None
                if code == 0 and checked.returncode == 0:
                    completed.add(epoch)
                    announce(f'Validated ep{epoch:04d} on GPU {gpu}; '
                             f'{len(completed)} complete')
                    summarize()
                    continue
                attempts[epoch] = attempts.get(epoch, 0) + 1
                log_path = RUN / 'logs' / f'ep{epoch:04d}.stdout.log'
                tail = log_path.read_text(errors='replace')[-6000:]
                if 'out of memory' in tail.lower() or 'cuda error: out of memory' in tail.lower():
                    slots[gpu] = max(0, sum(item[1] == gpu for item in active.values()))
                    announce(f'GPU {gpu} OOM: new slot limit {slots[gpu]}')
                detail = (f'exit code {code}' if checked is None else
                          checked.stderr.strip() or checked.stdout.strip())
                announce(f'Failed ep{epoch:04d} on GPU {gpu}: {detail}; '
                         f'attempt {attempts[epoch]}/3')
                if attempts[epoch] < 3:
                    queued.add(epoch)
                else:
                    failed.add(epoch)
            if queued:
                free = free_memory_mib()
                # Reserve memory immediately after each launch. Only one new
                # process per GPU per poll lets the next reading reflect its
                # actual allocation before filling another slot.
                for gpu in gpus:
                    if (not queued or slots[gpu] <= sum(item[1] == gpu for item in active.values())
                            or free[gpu] < args.min_free_mib + args.reserve_mib):
                        continue
                    epoch = max(queued)
                    queued.remove(epoch)
                    process, log = launch(epoch, gpu)
                    active[epoch] = (process, gpu, log)
            if args.max_epoch in completed and not active and not queued:
                break
            if not training_active() and not active and not queued:
                idle_without_training += 1
                if idle_without_training >= 3:
                    break
            else:
                idle_without_training = 0
            time.sleep(args.poll_seconds)
        summarize()
        announce(f'Scheduler finished: {len(completed)} complete, '
                 f'{len(failed)} failed, missing {sorted(set(range(1, args.max_epoch + 1)) - completed - failed)}')
        if failed:
            raise RuntimeError(f'Failed epochs: {sorted(failed)}')


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        announce(f'Scheduler stopped: {error}')
        sys.exit(1)
