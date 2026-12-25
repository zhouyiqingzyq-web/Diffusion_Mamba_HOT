"""Run one evaluator per epoch concurrently for the direct-head 3+4 tracker."""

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
CONFIG = 'deep_all_odtrack_direct_rgb_ep20_init_3t4s_replacement_in8_noacc'
OUTPUT = PROJECT / 'output' / 'output_odtrack_direct_rgb_ep20_init_3t4s_replacement_in8_noacc'
DATA = Path('/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/IMEC16Dataset/test')
ROOT = OUTPUT / 'epoch_eval_imec16'
RUN = ROOT / 'seed0'
CHECKPOINTS = OUTPUT / 'checkpoints/train/vipt' / CONFIG
SUMMARY_SCRIPT = PROJECT / 'scripts/summarize_spatiotemporal_epochs.py'
EPOCHS = (20, *range(1, 20))


class AdoptedProcess:
    """Track an evaluator that was started by an earlier scheduler."""

    def __init__(self, pid, start_time):
        self.pid = pid
        self.start_time = start_time

    def poll(self):
        try:
            state, start_time = process_state(self.pid)
        except (FileNotFoundError, ProcessLookupError):
            return 0
        return 0 if state == 'Z' or start_time != self.start_time else None


def process_state(pid):
    stat = (Path('/proc') / str(pid) / 'stat').read_text()
    fields = stat.rsplit(') ', 1)[1].split()
    return fields[0], fields[19]


def running_evaluators():
    """Find this run's active epochs without adopting other evaluations."""
    found = {}
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        try:
            command = [part.decode(errors='replace') for part in
                       (proc / 'cmdline').read_bytes().split(b'\0') if part]
            script_index = next((index for index, part in enumerate(command[1:], 1)
                                 if Path(part).name == 'test_hsi_mgpus_all.py'), None)
            if script_index is None:
                continue
            options = dict(zip(command[script_index + 1::2],
                               command[script_index + 2::2]))
            if options.get('--yaml_name') != CONFIG or options.get('--dataset_name') != 'IMEC16':
                continue
            checkpoint = Path(options.get('--model_path', ''))
            match = re.fullmatch(r'all_ViPTrack_ep(\d{4})\.pth\.tar', checkpoint.name)
            if not match or checkpoint.parent != CHECKPOINTS:
                continue
            epoch = int(match.group(1))
            if epoch not in EPOCHS:
                continue
            epoch_dir = RUN / f'ep{epoch:04d}'
            if (options.get('--result_dir') != str(epoch_dir / 'predictions') or
                    options.get('--metrics_file') != str(epoch_dir / 'metrics.json')):
                continue
            environment = (proc / 'environ').read_bytes().split(b'\0')
            visible = next((item.split(b'=', 1)[1] for item in environment
                            if item.startswith(b'CUDA_VISIBLE_DEVICES=')), None)
            if visible is None or not visible.isdigit():
                raise RuntimeError(f'Cannot determine GPU for evaluator PID {proc.name}')
            if epoch in found:
                raise RuntimeError(f'Duplicate running evaluators for ep{epoch:04d}')
            state, start_time = process_state(proc.name)
            if state != 'Z':
                found[epoch] = (AdoptedProcess(int(proc.name), start_time), int(visible))
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    return found


def announce(message):
    print(f'{time.strftime("%Y-%m-%d %H:%M:%S")} {message}', flush=True)


def free_memory_mib():
    output = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
        text=True)
    return [int(line.strip()) for line in output.splitlines()]


def validate(epoch):
    return subprocess.run(
        [str(PYTHON), str(SUMMARY_SCRIPT), '--root', str(ROOT),
         '--data-dir', str(DATA), '--seed', '0', '--config', CONFIG,
         '--require-epoch', str(epoch), '--validate-only'],
        cwd=PROJECT, text=True, capture_output=True)


def launch(epoch, gpu):
    label = f'ep{epoch:04d}'
    checkpoint = CHECKPOINTS / f'all_ViPTrack_{label}.pth.tar'
    epoch_dir = RUN / label
    (epoch_dir / 'predictions').mkdir(parents=True, exist_ok=True)
    log_path = RUN / 'logs' / f'{label}.stdout.log'
    log = log_path.open('w')
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
               MPLCONFIGDIR=f'/tmp/mpl_dassp_odtrack_direct_eval_gpu{gpu}')
    command = [str(PYTHON), '-u', 'tracking/test_hsi_mgpus_all.py',
               '--yaml_name', CONFIG, '--dataset_name', 'IMEC16',
               '--data_path', str(DATA), '--model_path', str(checkpoint),
               '--mode', 'sequential', '--threads', '1', '--num_gpus', '1',
               '--head_policy', 'generated', '--sample_ensemble', '1',
               '--seed', '0',
               '--result_dir', str(epoch_dir / 'predictions'),
               '--metrics_file', str(epoch_dir / 'metrics.json'),
               '--record_frame_diagnostics']
    process = subprocess.Popen(command, cwd=PROJECT, env=env,
                               stdout=log, stderr=subprocess.STDOUT)
    announce(f'Started {label} on GPU {gpu}, PID {process.pid}, log {log_path}')
    return process, epoch, log


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', default='0,1,2,3')
    parser.add_argument('--slots', default='0:3,1:2,2:7,3:8',
                        help='Maximum simultaneous checkpoints on each GPU')
    parser.add_argument('--min-free-mib', type=int, default=3000)
    parser.add_argument('--reserve-mib-per-eval', type=int, default=1500)
    parser.add_argument('--poll-seconds', type=int, default=20)
    parser.add_argument('--adopt-running', action='store_true',
                        help='Keep already running evaluators when replacing the scheduler')
    args = parser.parse_args()
    gpus = [int(value) for value in args.gpus.split(',')]
    slots = dict(tuple(int(part) for part in item.split(':'))
                 for item in args.slots.split(','))
    if (len(gpus) != len(set(gpus)) or set(slots) != set(gpus) or
            any(count < 1 for count in slots.values()) or
            args.min_free_mib < 1 or args.reserve_mib_per_eval < 1 or
            args.poll_seconds < 1):
        parser.error('GPU list must be unique and thresholds must be positive')
    available = free_memory_mib()
    if not gpus or any(gpu < 0 or gpu >= len(available) for gpu in gpus):
        parser.error(f'GPU list must use indices 0 through {len(available) - 1}')
    checkpoints = [CHECKPOINTS / f'all_ViPTrack_ep{epoch:04d}.pth.tar'
                   for epoch in EPOCHS]
    missing = [str(path) for path in checkpoints if not path.is_file() or path.stat().st_size == 0]
    if missing:
        raise FileNotFoundError(f'Missing checkpoints: {missing}')
    if len([path for path in DATA.iterdir() if path.is_dir()]) != 35:
        raise ValueError('Expected 35 IMEC16 sequences')

    (RUN / 'logs').mkdir(parents=True, exist_ok=True)
    with (RUN / 'scheduler_all_parallel.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (RUN / 'scheduler_all_parallel.pid').write_text(f'{os.getpid()}\n')
        adopted = running_evaluators() if args.adopt_running else {}
        pending = []
        for epoch in EPOCHS:
            metric = RUN / f'ep{epoch:04d}' / 'metrics.json'
            if metric.exists() and validate(epoch).returncode == 0:
                announce(f'Already validated ep{epoch:04d}')
            elif epoch in adopted:
                process, gpu = adopted[epoch]
                announce(f'Adopted ep{epoch:04d} on GPU {gpu}, PID {process.pid}')
            else:
                pending.append(epoch)
        active = {}
        for epoch, (process, gpu) in adopted.items():
            log = (RUN / 'logs' / f'ep{epoch:04d}.stdout.log').open('a')
            active[process.pid] = (process, epoch, gpu, log)
        disabled_gpus = set()
        failures = {epoch: 0 for epoch in pending}
        completed = len(EPOCHS) - len(pending) - len(adopted)
        announce(f'Queued {len(pending)} epochs; slots: {slots}; GPU free MiB: {available}')

        while pending or active:
            for pid, (process, epoch, gpu, log) in list(active.items()):
                returncode = process.poll()
                if returncode is None:
                    continue
                log.close()
                del active[pid]
                validation = validate(epoch) if returncode == 0 else None
                if returncode == 0 and validation.returncode == 0:
                    completed += 1
                    announce(f'Validated ep{epoch:04d} on GPU {gpu}; {completed}/{len(EPOCHS)} complete')
                else:
                    failures[epoch] += 1
                    detail = (validation.stderr.strip() if validation is not None
                              else f'exit code {returncode}')
                    announce(f'Failed ep{epoch:04d} on GPU {gpu}: {detail}')
                    if len(gpus) > 1 and len(disabled_gpus) < len(gpus) - 1:
                        disabled_gpus.add(gpu)
                        announce(f'Disabled GPU {gpu} after failure; retrying on another GPU')
                    if failures[epoch] >= 3:
                        raise RuntimeError(f'ep{epoch:04d} failed three times')
                    pending.insert(0, epoch)

            if pending:
                free = free_memory_mib()
                for gpu in gpus:
                    while (pending and gpu not in disabled_gpus and
                           sum(item[2] == gpu for item in active.values()) < slots[gpu] and
                           free[gpu] >= args.min_free_mib):
                        epoch = pending.pop(0)
                        process, epoch, log = launch(epoch, gpu)
                        active[process.pid] = (process, epoch, gpu, log)
                        free[gpu] -= args.reserve_mib_per_eval

            if pending or active:
                time.sleep(args.poll_seconds)

        summary = subprocess.run(
            [str(PYTHON), str(SUMMARY_SCRIPT), '--root', str(ROOT),
             '--data-dir', str(DATA), '--seed', '0', '--config', CONFIG],
            cwd=PROJECT, text=True, capture_output=True)
        if summary.returncode != 0:
            raise RuntimeError(summary.stderr.strip())
        announce(summary.stdout.strip())
        announce(f'All {len(EPOCHS)} checkpoints evaluated and validated')


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        announce(f'Scheduler stopped: {error}')
        sys.exit(1)
