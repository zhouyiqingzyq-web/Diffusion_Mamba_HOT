"""Evaluate every epoch 10–40 in a separate IMEC16 test process.

Epochs 10–14 come from the initial batch-2 run; epochs 15–40 come from
the batch-4 continuation. Each process writes to its own directory.
"""

import argparse
import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
PYTHON = Path('/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python')
DATA = Path('/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/IMEC16Dataset/test')
ORIGINAL = 'deep_all_spm_query_tmoe_rgb_ep07_init_3t4s_in2_noacc'
CONTINUED = 'deep_all_spm_query_tmoe_rgb_ep07_resume_ep14_in4_gpu1_to40'
ROOT = PROJECT / 'output' / 'output_spm_query_tmoe_rgb_ep07_resume_ep14_in4_gpu1_to40' / 'epoch_eval_imec16'
RUN = ROOT / 'seed0'
SUMMARY = PROJECT / 'scripts' / 'summarize_spatiotemporal_epochs.py'
EPOCHS = tuple(range(10, 41))


def checkpoint(epoch):
    config = ORIGINAL if epoch <= 14 else CONTINUED
    output = f'output_spm_query_tmoe_rgb_ep07_init_3t4s_in2_noacc' if epoch <= 14 else f'output_spm_query_tmoe_rgb_ep07_resume_ep14_in4_gpu1_to40'
    return PROJECT / 'output' / output / 'checkpoints' / 'train' / 'vipt' / config / f'all_ViPTrack_ep{epoch:04d}.pth.tar'


def announce(message):
    print(f'{time.strftime("%Y-%m-%d %H:%M:%S")} {message}', flush=True)


def free_memory_mib():
    raw = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free',
                                   '--format=csv,noheader,nounits'], text=True)
    return [int(line.strip()) for line in raw.splitlines()]


def validate(epoch):
    return subprocess.run([str(PYTHON), str(SUMMARY), '--root', str(ROOT),
                           '--data-dir', str(DATA), '--seed', '0', '--config', CONTINUED,
                           '--require-epoch', str(epoch), '--validate-only'],
                          cwd=PROJECT, capture_output=True, text=True)


def summarize():
    result = subprocess.run([str(PYTHON), str(SUMMARY), '--root', str(ROOT),
                             '--data-dir', str(DATA), '--seed', '0', '--config', CONTINUED],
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
               MPLCONFIGDIR=f'/tmp/mpl_dassp_spm_query_eval_gpu{gpu}')
    command = [str(PYTHON), '-u', 'tracking/test_hsi_mgpus_all.py',
               '--yaml_name', CONTINUED, '--dataset_name', 'IMEC16',
               '--data_path', str(DATA), '--model_path', str(checkpoint(epoch)),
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
    announce(f'Started {label} on GPU {gpu}, PID {process.pid}; checkpoint {checkpoint(epoch)}')
    return process, log


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', default='1,2')
    parser.add_argument('--slots', default='1:2,2:1')
    parser.add_argument('--min-free-mib', type=int, default=5000)
    parser.add_argument('--reserve-mib-per-eval', type=int, default=3500)
    parser.add_argument('--poll-seconds', type=int, default=20)
    args = parser.parse_args()
    gpus = [int(item) for item in args.gpus.split(',')]
    slots = {int(gpu): int(count) for gpu, count in
             (entry.split(':') for entry in args.slots.split(','))}
    if not gpus or len(gpus) != len(set(gpus)) or set(gpus) != set(slots) or \
            any(count < 1 for count in slots.values()):
        parser.error('GPU indices must be unique and each slot count positive')
    free = free_memory_mib()
    if any(gpu < 0 or gpu >= len(free) for gpu in gpus):
        parser.error(f'GPU indices must be between 0 and {len(free)-1}')
    if len([item for item in DATA.iterdir() if item.is_dir()]) != 35:
        raise ValueError('Expected 35 IMEC16 test sequences')
    missing = [str(checkpoint(epoch)) for epoch in EPOCHS
               if not checkpoint(epoch).is_file() or checkpoint(epoch).stat().st_size == 0]
    if missing:
        raise FileNotFoundError(f'Missing checkpoints: {missing}')

    (RUN / 'logs').mkdir(parents=True, exist_ok=True)
    with (RUN / 'scheduler.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (RUN / 'scheduler.pid').write_text(f'{os.getpid()}\n')
        pending = []
        for epoch in EPOCHS:
            if (RUN / f'ep{epoch:04d}' / 'metrics.json').exists() and validate(epoch).returncode == 0:
                announce(f'Already validated ep{epoch:04d}')
            else:
                pending.append(epoch)
        active = {}
        failures = {epoch: 0 for epoch in EPOCHS}
        completed = len(EPOCHS) - len(pending)
        announce(f'Queued {len(pending)} separate evaluations; slots {slots}; free MiB {free}')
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
                    announce(f'Validated ep{epoch:04d} on GPU {gpu}; {completed}/{len(EPOCHS)} complete')
                    summarize()
                else:
                    failures[epoch] += 1
                    detail = f'exit code {code}' if checked is None else checked.stderr.strip()
                    announce(f'Failed ep{epoch:04d} on GPU {gpu}: {detail}; see logs/ep{epoch:04d}.stdout.log')
                    if failures[epoch] >= 3:
                        raise RuntimeError(f'ep{epoch:04d} failed three times')
                    pending.insert(0, epoch)

            if pending:
                free = free_memory_mib()
                for gpu in gpus:
                    while pending and sum(item[2] == gpu for item in active.values()) < slots[gpu] \
                            and free[gpu] >= args.min_free_mib:
                        epoch = pending.pop(0)
                        process, log = launch(epoch, gpu)
                        active[process.pid] = (process, epoch, gpu, log)
                        free[gpu] -= args.reserve_mib_per_eval
            if pending or active:
                time.sleep(args.poll_seconds)
        announce(f'All {len(EPOCHS)} checkpoints evaluated and validated')


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        announce(f'Scheduler stopped: {error}')
        sys.exit(1)
