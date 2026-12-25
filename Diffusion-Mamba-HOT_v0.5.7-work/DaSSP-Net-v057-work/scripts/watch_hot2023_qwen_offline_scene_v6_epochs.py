"""Evaluate every completed offline-Qwen v6 epoch on HOT2023 validation.

The watcher runs independently of training. Each epoch gets its own evaluator
process and result directory; the final 87-sequence metrics are published by
evaluate_hot2023_validation_epoch.py only after all domains finish.
"""

import csv
import fcntl
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
CONFIG = 'layerwise_hot2023_qwen_offline_scene_v6_20ep'
ROOT = PROJECT / 'output' / f'output_{CONFIG}'
CHECKPOINTS = ROOT / 'checkpoints' / 'train' / 'vipt' / CONFIG
EVAL = ROOT / 'epoch_eval_hot2023_validation' / 'seed0'
DOMAINS = {'VIS': 46, 'NIR': 30, 'RedNIR': 11}
GPU_IDS = (0, 2)  # GPU 1 is training; GPU 3 is occupied by another project.
MAX_EPOCH = 20


def report(message):
    line = f'{datetime.now().astimezone().isoformat(timespec="seconds")} {message}'
    print(line, flush=True)
    with (EVAL / 'watcher_events.log').open('a', encoding='utf-8') as stream:
        stream.write(line + '\n')


def completed_metrics(epoch):
    path = EVAL / f'ep{epoch:04d}' / 'metrics.json'
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
        expected_checkpoint = CHECKPOINTS / f'all_ViPTrack_ep{epoch:04d}.pth.tar'
        if (data.get('config') != CONFIG or data.get('epoch') != epoch or
                data.get('sequences') != sum(DOMAINS.values()) or
                Path(data.get('checkpoint', '')).resolve() != expected_checkpoint.resolve() or
                len(data.get('per_sequence_auc', {})) != sum(DOMAINS.values()) or
                any(data.get('domains', {}).get(name, {}).get('sequences') != count
                    for name, count in DOMAINS.items())):
            return None
        return data
    except (OSError, ValueError, TypeError):
        return None


def ready_checkpoint(epoch):
    path = CHECKPOINTS / f'all_ViPTrack_ep{epoch:04d}.pth.tar'
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    # Training writes multi-GB checkpoints directly. Wait for a complete,
    # settled file before letting torch.load read it.
    return path if stat.st_size > 1_500_000_000 and time.time() - stat.st_mtime > 20 else None


def free_gpu_memory():
    result = subprocess.run(
        ['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'],
        check=True, capture_output=True, text=True, timeout=20)
    return {int(parts[0]): int(parts[1]) for line in result.stdout.splitlines()
            if len(parts := [part.strip() for part in line.split(',')]) == 2}


def write_summary(metrics):
    temporary = EVAL / 'summary.csv.tmp'
    with temporary.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('epoch', 'auc_all', 'auc_vis', 'auc_nir', 'auc_rednir'))
        for epoch in sorted(metrics):
            value = metrics[epoch]
            writer.writerow((epoch, value['auc'], *(value['domains'][name]['auc']
                                                    for name in DOMAINS)))
    temporary.replace(EVAL / 'summary.csv')


def write_status(completed, jobs, failures):
    payload = {
        'updated_at': datetime.now().astimezone().isoformat(timespec='seconds'),
        'config': CONFIG,
        'dataset': 'HOT2023 validation',
        'expected_epochs': MAX_EPOCH,
        'completed_epochs': sorted(completed),
        'running': {str(epoch): {'pid': process.pid, 'gpu': gpu}
                    for epoch, (process, gpu) in jobs.items()},
        'failed_attempts': {str(epoch): count for epoch, count in failures.items() if count},
        'awaiting_checkpoint_epochs': [epoch for epoch in range(1, MAX_EPOCH + 1)
                                       if epoch not in completed and not ready_checkpoint(epoch)],
    }
    temporary = EVAL / 'watcher_status.json.tmp'
    temporary.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
    temporary.replace(EVAL / 'watcher_status.json')


def launch(epoch, gpu, checkpoint):
    result = EVAL / f'ep{epoch:04d}'
    result.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, '-u', str(PROJECT / 'scripts/evaluate_hot2023_validation_epoch.py'),
               '--checkpoint', str(checkpoint), '--config', CONFIG,
               '--epoch', str(epoch), '--result-dir', str(result),
               '--metrics-file', str(result / 'metrics.json')]
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu),
                       OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    with (result / 'eval.stdout.log').open('a', encoding='utf-8') as stream:
        process = subprocess.Popen(command, cwd=PROJECT, env=environment,
                                   stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    report(f'epoch {epoch} evaluation started: pid={process.pid}, GPU={gpu}')
    return process


def main():
    EVAL.mkdir(parents=True, exist_ok=True)
    singleton = (EVAL / '.watcher.lock').open('w')
    fcntl.flock(singleton, fcntl.LOCK_EX | fcntl.LOCK_NB)
    jobs = {}
    failures = {}
    retry_after = {}
    last_completed = None
    report(f'watcher started: GPUs={GPU_IDS}, epochs=1..{MAX_EPOCH}')
    while True:
        completed = {epoch: data for epoch in range(1, MAX_EPOCH + 1)
                     if (data := completed_metrics(epoch)) is not None}
        if sorted(completed) != last_completed:
            write_summary(completed)
            last_completed = sorted(completed)
            report(f'completed epochs: {last_completed}')
        for epoch, (process, gpu) in list(jobs.items()):
            result = process.poll()
            if result is None:
                continue
            del jobs[epoch]
            if result == 0 and completed_metrics(epoch) is not None:
                report(f'epoch {epoch} evaluation finished on GPU {gpu}')
            else:
                failures[epoch] = failures.get(epoch, 0) + 1
                retry_after[epoch] = time.monotonic() + 120
                report(f'epoch {epoch} evaluation failed: exit={result}, '
                       f'attempt={failures[epoch]}; inspect ep{epoch:04d}/eval.stdout.log')
        if len(completed) == MAX_EPOCH:
            write_status(completed, jobs, failures)
            report('all epoch evaluations finished')
            return
        try:
            free = free_gpu_memory()
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            report(f'GPU memory query failed: {exc}')
            free = {}
        busy = {gpu for _, gpu in jobs.values()}
        for epoch in range(1, MAX_EPOCH + 1):
            if (epoch in completed or epoch in jobs or failures.get(epoch, 0) >= 3 or
                    time.monotonic() < retry_after.get(epoch, 0) or
                    (checkpoint := ready_checkpoint(epoch)) is None):
                continue
            candidates = [gpu for gpu in GPU_IDS if gpu not in busy and free.get(gpu, 0) >= 8000]
            if not candidates:
                break
            gpu = max(candidates, key=lambda index: free[index])
            jobs[epoch] = (launch(epoch, gpu, checkpoint), gpu)
            busy.add(gpu)
        write_status(completed, jobs, failures)
        time.sleep(20)


if __name__ == '__main__':
    main()
