"""Run each Qwen HOT2023 checkpoint in its own GPU evaluation process.

This dispatcher keeps one child evaluation per eligible GPU, waits for newly
saved checkpoints, and skips completed or already-running external epochs.
The existing epoch evaluator checks all 87 validation sequences before it
atomically publishes an epoch's metrics.json.
"""

import argparse
import fcntl
import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

from watch_hot2023_qwen_epochs import CHECKPOINTS, CONFIG, EVAL, PROJECT, PYTHON, write_summary


STATUS = EVAL / 'dispatcher_status.json'
CONTROLLER = EVAL / 'dispatcher_events.log'
DOMAINS = {'VIS': 46, 'NIR': 30, 'RedNIR': 11}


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


def gpu_free_mib():
    command = ['nvidia-smi', '--query-gpu=index,memory.free',
               '--format=csv,noheader,nounits']
    result = subprocess.run(command, capture_output=True, text=True,
                            timeout=20, check=True)
    return {int(parts[0]): int(parts[1]) for line in result.stdout.splitlines()
            if (parts := [part.strip() for part in line.split(',')]) and len(parts) == 2}


def publish_status(completed, jobs, external, failures, max_epoch):
    status = {
        'updated_at': datetime.now().astimezone().isoformat(timespec='seconds'),
        'config': CONFIG, 'dataset': 'HOT2023 validation',
        'expected_epochs': max_epoch,
        'completed_epochs': completed,
        'running': {str(epoch): {'pid': process.pid, 'gpu': gpu}
                    for epoch, (process, gpu) in jobs.items()},
        'external_running_epochs': sorted(external - set(jobs)),
        'failed_attempts': {str(epoch): count for epoch, count in failures.items() if count},
        'pending_epochs': [epoch for epoch in range(1, max_epoch + 1)
                           if epoch not in completed and epoch not in jobs and
                           epoch not in external and ready_checkpoint(epoch)],
        'awaiting_checkpoint_epochs': [epoch for epoch in range(1, max_epoch + 1)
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
    parser = argparse.ArgumentParser()
    parser.add_argument('--max-epoch', type=int, default=40)
    parser.add_argument('--gpu-ids', type=int, nargs='*', default=None)
    parser.add_argument('--min-free-mib', type=int, default=4700)
    parser.add_argument('--poll-seconds', type=int, default=20)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.max_epoch < 1 or args.min_free_mib < 3000 or args.poll_seconds < 5:
        raise ValueError('Invalid dispatcher limits')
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
    event(f'dispatcher started; max_epoch={args.max_epoch}, '
          f'min_free_mib={args.min_free_mib}, gpu_ids={args.gpu_ids or "all"}')
    while True:
        completed = sorted(epoch for epoch in range(1, args.max_epoch + 1)
                           if valid_metrics(epoch))
        if completed != last_completed:
            write_summary()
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
        if len(completed) == args.max_epoch:
            publish_status(completed, jobs, set(), failures, args.max_epoch)
            event('all epoch evaluations completed')
            return
        external = external_epochs()
        ready = {epoch: checkpoint for epoch in range(1, args.max_epoch + 1)
                 if epoch not in completed and (checkpoint := ready_checkpoint(epoch))}
        available = [epoch for epoch in sorted(ready)
                     if epoch not in jobs and epoch not in external and
                     failures.get(epoch, 0) < 3 and
                     time.monotonic() >= retry_after.get(epoch, 0)]
        # Pair the newest checkpoint with the oldest missing epoch. This keeps
        # up with training while also filling the full 1..40 evaluation table.
        if available:
            available = [available[-1]] + available[:-1]
        try:
            gpus = gpu_free_mib()
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            event(f'GPU query failed: {exc}')
            gpus = {}
        busy_gpus = {gpu for _, gpu in jobs.values()}
        usable = sorted(((gpu, free) for gpu, free in gpus.items()
                         if free >= args.min_free_mib and gpu not in busy_gpus and
                         (args.gpu_ids is None or gpu in args.gpu_ids)),
                        key=lambda item: item[1], reverse=True)
        publish_status(completed, jobs, external, failures, args.max_epoch)
        if args.dry_run:
            event(f'dry run: {len(available)} ready epochs, '
                  f'eligible GPUs={usable}, external={sorted(external)}')
            return
        for (gpu, _), epoch in zip(usable, available):
            jobs[epoch] = (launch(epoch, gpu, ready[epoch]), gpu)
        if usable and available:
            publish_status(completed, jobs, external, failures, args.max_epoch)
        time.sleep(args.poll_seconds)


if __name__ == '__main__':
    main()
