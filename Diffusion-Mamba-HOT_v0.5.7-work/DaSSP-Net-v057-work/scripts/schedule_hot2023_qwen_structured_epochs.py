"""Run each Qwen HOT2023 checkpoint in its own GPU evaluation process.

This dispatcher starts one evaluation process per checkpoint as GPU capacity
allows, waits for newly saved checkpoints, and skips completed or running epochs.
The existing epoch evaluator checks all 87 validation sequences before it
atomically publishes an epoch's metrics.json.
"""

import argparse
import csv
import fcntl
import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

from watch_hot2023_qwen_structured_epochs import PROJECT, PYTHON


CONFIG = 'layerwise_hot2023_qwen_structured_ep8_v3'
ROOT = PROJECT / 'output' / f'output_{CONFIG}'
CHECKPOINTS = ROOT / 'checkpoints' / 'train' / 'vipt' / CONFIG
EVAL = ROOT / 'epoch_eval_hot2023_validation' / 'seed0'
STATUS = EVAL / 'dispatcher_status.json'
CONTROLLER = EVAL / 'dispatcher_events.log'
DOMAINS = {'VIS': 46, 'NIR': 30, 'RedNIR': 11}


def write_summary(start_epoch, max_epoch):
    rows = []
    for epoch in range(start_epoch, max_epoch + 1):
        path = EVAL / f'ep{epoch:04d}' / 'metrics.json'
        if not path.is_file():
            continue
        data = json.loads(path.read_text())
        if data.get('config') == CONFIG and data.get('sequences') == 87:
            rows.append((epoch, data['auc'], *(data['domains'][domain]['auc']
                         for domain in DOMAINS)))
    temporary = EVAL / 'summary.csv.tmp'
    with temporary.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('epoch', 'auc_all', 'auc_vis', 'auc_nir', 'auc_rednir'))
        writer.writerows(rows)
    temporary.replace(EVAL / 'summary.csv')


def event(message):
    line = f'{datetime.now().astimezone().isoformat(timespec="seconds")} {message}'
    print(line, flush=True)
    with CONTROLLER.open('a', encoding='utf-8') as stream:
        stream.write(line + '\n')


def valid_metrics(epoch):
    path = EVAL / f'ep{epoch:04d}' / 'metrics.json'
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
        return (data.get('config') == CONFIG and data.get('epoch') == epoch and
                data.get('sequences') == 87 and
                all(data.get('domains', {}).get(name, {}).get('sequences') == count
                    for name, count in DOMAINS.items()) and
                len(data.get('per_sequence_auc', {})) == 87)
    except (OSError, ValueError, TypeError):
        return False


def ready_checkpoint(epoch):
    path = CHECKPOINTS / f'all_ViPTrack_ep{epoch:04d}.pth.tar'
    try:
        info = path.stat()
        return path if info.st_size > 1_500_000_000 and time.time() - info.st_mtime >= 10 else None
    except FileNotFoundError:
        return None


def external_epochs():
    """Find epoch evaluator Python processes launched outside this dispatcher."""
    found = set()
    for proc in Path('/proc').iterdir():
        if not proc.name.isdecimal():
            continue
        try:
            argv = (proc / 'cmdline').read_bytes().decode(errors='replace').split('\0')
        except (OSError, ProcessLookupError):
            continue
        if (not any(Path(arg).name == 'evaluate_hot2023_validation_epoch.py' for arg in argv)
                or '--config' not in argv or '--epoch' not in argv):
            continue
        try:
            if argv[argv.index('--config') + 1] == CONFIG:
                found.add(int(argv[argv.index('--epoch') + 1]))
        except (IndexError, ValueError):
            continue
    return found


def active_gpu_slots():
    """Count epoch/GPU pairs, including external evaluators and their trackers.

    Parent evaluator and child tracker for one epoch share one slot. An extra
    domain process on another GPU counts as a separate slot.
    """
    slots = set()
    for proc in Path('/proc').iterdir():
        if not proc.name.isdecimal():
            continue
        try:
            argv = (proc / 'cmdline').read_bytes().decode(errors='replace').split('\0')
            environment = (proc / 'environ').read_bytes().decode(errors='replace').split('\0')
        except (OSError, ProcessLookupError, PermissionError):
            continue
        executable = {Path(arg).name for arg in argv}
        if not executable.intersection(('evaluate_hot2023_validation_epoch.py',
                                        'test_hsi_mgpus_all.py')) or '--epoch' not in argv:
            continue
        try:
            matching_config = (('--config' in argv and
                                argv[argv.index('--config') + 1] == CONFIG) or
                               ('--yaml_name' in argv and
                                argv[argv.index('--yaml_name') + 1] == CONFIG))
            if not matching_config:
                continue
            gpu = next((item.split('=', 1)[1] for item in environment
                        if item.startswith('CUDA_VISIBLE_DEVICES=')), None)
            if gpu is not None and gpu.isdecimal():
                slots.add((int(argv[argv.index('--epoch') + 1]), int(gpu)))
        except (IndexError, ValueError):
            continue
    return slots


def gpu_free_mib():
    command = ['nvidia-smi', '--query-gpu=index,memory.free',
               '--format=csv,noheader,nounits']
    result = subprocess.run(command, capture_output=True, text=True,
                            timeout=20, check=True)
    return {int(parts[0]): int(parts[1]) for line in result.stdout.splitlines()
            if (parts := [part.strip() for part in line.split(',')]) and len(parts) == 2}


def publish_status(completed, jobs, external, failures, start_epoch, max_epoch):
    status = {
        'updated_at': datetime.now().astimezone().isoformat(timespec='seconds'),
        'config': CONFIG, 'dataset': 'HOT2023 validation',
        'start_epoch': start_epoch, 'end_epoch': max_epoch,
        'expected_epochs': max_epoch - start_epoch + 1,
        'completed_epochs': completed,
        'running': {str(epoch): {'pid': process.pid, 'gpu': gpu}
                    for epoch, (process, gpu) in jobs.items()},
        'external_running_epochs': sorted(external - set(jobs)),
        'failed_attempts': {str(epoch): count for epoch, count in failures.items() if count},
        'pending_epochs': [epoch for epoch in range(start_epoch, max_epoch + 1)
                           if epoch not in completed and epoch not in jobs and
                           epoch not in external and ready_checkpoint(epoch)],
        'awaiting_checkpoint_epochs': [epoch for epoch in range(start_epoch, max_epoch + 1)
                                       if epoch not in completed and not ready_checkpoint(epoch)],
    }
    temporary = STATUS.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(status, indent=2) + '\n', encoding='utf-8')
    temporary.replace(STATUS)


def launch(epoch, gpu, checkpoint):
    result = EVAL / f'ep{epoch:04d}'
    result.mkdir(parents=True, exist_ok=True)
    command = [PYTHON, '-u', str(PROJECT / 'scripts/evaluate_hot2023_validation_epoch.py'),
               '--checkpoint', str(checkpoint), '--config', CONFIG,
               '--epoch', str(epoch), '--result-dir', str(result),
               '--metrics-file', str(result / 'metrics.json')]
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu),
                       OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    with (result / 'eval.stdout.log').open('a', encoding='utf-8') as stream:
        process = subprocess.Popen(command, cwd=PROJECT, env=environment,
                                   stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    event(f'ep{epoch:04d} started pid={process.pid} gpu={gpu}')
    return process


def main():
    global CONFIG, ROOT, CHECKPOINTS, EVAL, STATUS, CONTROLLER
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=CONFIG)
    parser.add_argument('--start-epoch', type=int, default=1)
    parser.add_argument('--max-epoch', type=int, default=20)
    parser.add_argument('--gpu-ids', type=int, nargs='*', default=[0, 2])
    parser.add_argument('--min-free-mib', type=int, default=4700)
    parser.add_argument('--max-slots-per-gpu', type=int, default=4)
    parser.add_argument('--reserve-mib', type=int, default=3000)
    parser.add_argument('--poll-seconds', type=int, default=20)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if (args.start_epoch < 1 or args.max_epoch < args.start_epoch or
            args.min_free_mib < 3000 or args.poll_seconds < 5 or
            args.max_slots_per_gpu < 1 or args.reserve_mib < 1500):
        raise ValueError('Invalid dispatcher limits')
    CONFIG = args.config
    ROOT = PROJECT / 'output' / f'output_{CONFIG}'
    CHECKPOINTS = ROOT / 'checkpoints' / 'train' / 'vipt' / CONFIG
    EVAL = ROOT / 'epoch_eval_hot2023_validation' / 'seed0'
    STATUS = EVAL / 'dispatcher_status.json'
    CONTROLLER = EVAL / 'dispatcher_events.log'
    EVAL.mkdir(parents=True, exist_ok=True)
    singleton = (EVAL / '.dispatcher.lock').open('w')
    try:
        fcntl.flock(singleton, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError('A Qwen HOT2023 dispatcher is already running') from exc
    jobs = {}
    failures = {}
    retry_after = {}
    last_completed = None
    event(f'dispatcher started; epochs={args.start_epoch}-{args.max_epoch}, '
          f'min_free_mib={args.min_free_mib}, gpu_ids={args.gpu_ids or "all"}')
    while True:
        completed = sorted(epoch for epoch in range(args.start_epoch, args.max_epoch + 1)
                           if valid_metrics(epoch))
        if completed != last_completed:
            write_summary(args.start_epoch, args.max_epoch)
            last_completed = completed
            event(f'completed epochs: {completed}')
        for epoch, (process, gpu) in list(jobs.items()):
            returncode = process.poll()
            if returncode is None:
                continue
            del jobs[epoch]
            if returncode == 0 and valid_metrics(epoch):
                event(f'ep{epoch:04d} completed on gpu={gpu}')
            else:
                failures[epoch] = failures.get(epoch, 0) + 1
                retry_after[epoch] = time.monotonic() + 90
                event(f'ep{epoch:04d} failed code={returncode} '
                      f'attempt={failures[epoch]}; see ep{epoch:04d}/eval.stdout.log')
        if len(completed) == args.max_epoch - args.start_epoch + 1:
            publish_status(completed, jobs, set(), failures,
                           args.start_epoch, args.max_epoch)
            event('all epoch evaluations completed')
            return
        external = external_epochs()
        ready = {epoch: checkpoint for epoch in range(args.start_epoch, args.max_epoch + 1)
                 if epoch not in completed and not valid_metrics(epoch) and
                 (checkpoint := ready_checkpoint(epoch))}
        available = [epoch for epoch in sorted(ready)
                     if epoch not in jobs and epoch not in external and
                     failures.get(epoch, 0) < 3 and
                     time.monotonic() >= retry_after.get(epoch, 0)]
        # Test every available checkpoint in its own process. Older epochs
        # retain priority so the summary fills in chronological order.
        try:
            gpus = gpu_free_mib()
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            event(f'GPU query failed: {exc}')
            gpus = {}
        slots = active_gpu_slots()
        counts = {gpu: sum(1 for _, device in slots if device == gpu)
                  for gpu in gpus}
        usable = sorted(((gpu, free, counts[gpu]) for gpu, free in gpus.items()
                         if free >= args.min_free_mib and
                         (args.gpu_ids is None or gpu in args.gpu_ids)),
                        key=lambda item: (item[2], -item[1]))
        publish_status(completed, jobs, external, failures,
                       args.start_epoch, args.max_epoch)
        if args.dry_run:
            event(f'dry run: {len(available)} ready epochs, '
                  f'eligible GPUs={usable}, external={sorted(external)}')
            return
        launched = {gpu: 0 for gpu in gpus}
        for epoch in available:
            candidates = [gpu for gpu, free, _ in usable
                          if counts[gpu] < args.max_slots_per_gpu and
                          free - launched[gpu] * args.reserve_mib >=
                          args.min_free_mib + args.reserve_mib]
            if not candidates:
                break
            gpu = min(candidates, key=lambda device: (counts[device],
                                                    -gpus[device]))
            jobs[epoch] = (launch(epoch, gpu, ready[epoch]), gpu)
            counts[gpu] += 1
            launched[gpu] += 1
        if any(launched.values()):
            publish_status(completed, jobs, external, failures,
                           args.start_epoch, args.max_epoch)
        time.sleep(args.poll_seconds)


if __name__ == '__main__':
    main()
