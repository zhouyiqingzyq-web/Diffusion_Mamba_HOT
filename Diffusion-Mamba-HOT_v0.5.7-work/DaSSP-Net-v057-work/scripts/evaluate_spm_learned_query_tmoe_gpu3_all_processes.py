"""Launch one IMEC16 evaluator process per epoch, all pinned to GPU 3.

All available epochs get their own process immediately. A small number of
processes may load the model on GPU 3 at once; the others wait for a free slot
without allocating CUDA memory. Newly completed checkpoints are discovered
until training finishes. Each result is validated before entering summary.csv.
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
SLOT_LIMIT = RUN / 'gpu3_max_slots.txt'
GPU = 3
MAX_EPOCH = 40
MIN_FREE_MIB = 3500


def announce(message):
    print(f'{time.strftime("%Y-%m-%d %H:%M:%S")} {message}', flush=True)


def gpu3_free_mib():
    raw = subprocess.check_output(
        ['nvidia-smi', '-i', str(GPU), '--query-gpu=memory.free',
         '--format=csv,noheader,nounits'], text=True)
    return int(raw.strip())


def complete_checkpoints():
    now = time.time()
    result = set()
    for path in CHECKPOINTS.glob('all_ViPTrack_ep*.pth.tar'):
        match = PATTERN.fullmatch(path.name)
        if not match or not 1 <= (epoch := int(match.group(1))) <= MAX_EPOCH:
            continue
        stat = path.stat()
        if stat.st_size >= 1_500_000_000 and now - stat.st_mtime >= 45:
            result.add(epoch)
    return result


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
        announce(f'Summary deferred: {result.stderr.strip() or result.stdout.strip()}')
    else:
        announce(result.stdout.strip())


def training_active():
    try:
        pid = int((OUTPUT / 'train_pipeline' / 'train.pid').read_text().strip())
        command = (Path('/proc') / str(pid) / 'cmdline').read_bytes()
        return b'run_training.py' in command and CONFIG.encode() in command
    except (OSError, ValueError):
        return False


def worker(epoch):
    label = f'ep{epoch:04d}'
    checkpoint = CHECKPOINTS / f'all_ViPTrack_{label}.pth.tar'
    epoch_dir = RUN / label
    epoch_dir.joinpath('predictions').mkdir(parents=True, exist_ok=True)
    announce(f'{label} worker PID {os.getpid()} waiting for GPU {GPU} slot')
    while True:
        allowed = int(SLOT_LIMIT.read_text().strip())
        for slot in range(allowed):
            slot_file = (RUN / f'gpu3_slot_{slot}.lock').open('a+')
            try:
                fcntl.flock(slot_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                slot_file.close()
                continue
            if gpu3_free_mib() < MIN_FREE_MIB:
                fcntl.flock(slot_file, fcntl.LOCK_UN)
                slot_file.close()
                break
            # Keep this lock through exec and through the evaluation process.
            os.set_inheritable(slot_file.fileno(), True)
            announce(f'{label} acquired GPU {GPU} slot {slot}; '
                     f'free {gpu3_free_mib()} MiB; checkpoint {checkpoint}')
            env = os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES=str(GPU), OMP_NUM_THREADS='1',
                       MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                       NUMEXPR_NUM_THREADS='1',
                       MPLCONFIGDIR=f'/tmp/mpl_dassp_integrated_eval_{label}')
            command = [str(PYTHON), '-u', 'tracking/test_hsi_mgpus_all.py',
                       '--yaml_name', CONFIG, '--dataset_name', 'IMEC16',
                       '--data_path', str(DATA), '--model_path', str(checkpoint),
                       '--mode', 'sequential', '--threads', '1', '--num_gpus', '1',
                       '--head_policy', 'generated', '--sample_ensemble', '1',
                       '--seed', '0',
                       '--result_dir', str(epoch_dir / 'predictions'),
                       '--metrics_file', str(epoch_dir / 'metrics.json'),
                       '--record_frame_diagnostics']
            os.execvpe(str(PYTHON), command, env)
        time.sleep(15)


def controller(slots, poll_seconds):
    if not 1 <= slots <= 8 or poll_seconds < 1:
        raise ValueError('GPU slot count must be 1..8 and poll interval positive')
    if len([path for path in DATA.iterdir() if path.is_dir()]) != 35:
        raise ValueError('Expected 35 IMEC16 test sequences')
    RUN.joinpath('logs').mkdir(parents=True, exist_ok=True)
    with (RUN / 'gpu3_controller.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        SLOT_LIMIT.write_text(f'{slots}\n')
        (RUN / 'gpu3_controller.pid').write_text(f'{os.getpid()}\n')
        announce(f'GPU {GPU} all-epoch controller started: {slots} CUDA slots, '
                 f'{gpu3_free_mib()} MiB free')
        active = {}
        completed = set()
        failed = set()
        attempts = {}
        idle_after_train = 0
        while True:
            for epoch in sorted(complete_checkpoints(), reverse=True):
                if epoch in active or epoch in completed or epoch in failed:
                    continue
                metric = RUN / f'ep{epoch:04d}' / 'metrics.json'
                if metric.is_file() and validate(epoch).returncode == 0:
                    completed.add(epoch)
                    continue
                label = f'ep{epoch:04d}'
                log_path = RUN / 'logs' / f'{label}.stdout.log'
                log = log_path.open('w')
                try:
                    process = subprocess.Popen(
                        [str(PYTHON), '-u', str(Path(__file__).resolve()),
                         '--worker-epoch', str(epoch)],
                        cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT,
                        env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(GPU)))
                finally:
                    log.close()
                active[epoch] = process
                announce(f'Opened independent {label} process PID {process.pid} '
                         f'for GPU {GPU}; log {log_path}')
            for epoch, process in list(active.items()):
                code = process.poll()
                if code is None:
                    continue
                del active[epoch]
                checked = validate(epoch) if code == 0 else None
                if code == 0 and checked.returncode == 0:
                    completed.add(epoch)
                    announce(f'Validated ep{epoch:04d}: {len(completed)} complete')
                    summarize()
                    continue
                attempts[epoch] = attempts.get(epoch, 0) + 1
                log_path = RUN / 'logs' / f'ep{epoch:04d}.stdout.log'
                tail = log_path.read_text(errors='replace')[-6000:]
                if 'out of memory' in tail.lower():
                    slots = max(1, slots - 1)
                    SLOT_LIMIT.write_text(f'{slots}\n')
                    announce(f'GPU {GPU} OOM; reduced CUDA slots to {slots}')
                detail = (f'exit code {code}' if checked is None else
                          checked.stderr.strip() or checked.stdout.strip())
                announce(f'Failed ep{epoch:04d}: {detail}; '
                         f'attempt {attempts[epoch]}/3')
                if attempts[epoch] >= 3:
                    failed.add(epoch)
            if MAX_EPOCH in completed and not active:
                break
            if not training_active() and not active:
                idle_after_train += 1
                if idle_after_train >= 3:
                    break
            else:
                idle_after_train = 0
            time.sleep(poll_seconds)
        summarize()
        announce(f'Finished: completed {len(completed)}, failed {sorted(failed)}, '
                 f'missing {sorted(set(range(1, MAX_EPOCH + 1)) - completed - failed)}')
        if failed:
            raise RuntimeError(f'Failed epochs: {sorted(failed)}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker-epoch', type=int)
    parser.add_argument('--slots', type=int, default=5)
    parser.add_argument('--poll-seconds', type=int, default=20)
    args = parser.parse_args()
    if args.worker_epoch is None:
        controller(args.slots, args.poll_seconds)
    elif 1 <= args.worker_epoch <= MAX_EPOCH:
        worker(args.worker_epoch)
    else:
        parser.error('Worker epoch must be within 1..40')


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        announce(f'Evaluation stopped: {error}')
        sys.exit(1)
