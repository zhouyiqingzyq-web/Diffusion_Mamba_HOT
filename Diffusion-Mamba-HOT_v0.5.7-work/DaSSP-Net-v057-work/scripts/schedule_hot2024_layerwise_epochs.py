"""Open an independent HOT2024 evaluator for every layerwise-query epoch.

Workers wait without touching CUDA until a GPU has enough free memory. At most
one evaluator from this job occupies each GPU. Other projects' processes are
never managed by this scheduler.
"""

import argparse
import csv
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
PYTHON = Path('/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python')
CONFIG = 'deep_all_layerwise_spectral_query_vipt_init_1t4s_in4_noacc_fp32cross'
OUTPUT = PROJECT / 'output' / 'output_layerwise_spectral_query_vipt_init_1t4s_in4_noacc_fp32cross'
CHECKPOINT_DIR = OUTPUT / 'checkpoints' / 'train' / 'vipt' / CONFIG
DATA_ROOT = Path('/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/HOTC2024')
MANIFEST = Path('/data/zhouyiqing/tmp/DiffusionHyperTrack/BiSSTDiffTrack-16B/experiments/splits/hot2024/test_all_modalities.txt')
ROOT = OUTPUT / 'epoch_eval_hot2024_proxy_rgb' / 'seed0'
MIN_FREE_MIB = 5500
MAX_EPOCH = 40


def announce(message):
    print(f'{time.strftime("%Y-%m-%d %H:%M:%S")} {message}', flush=True)


def checkpoints():
    paths = {}
    for epoch in range(1, MAX_EPOCH + 1):
        path = CHECKPOINT_DIR / f'all_ViPTrack_ep{epoch:04d}.pth.tar'
        if path.is_file() and path.stat().st_size > 1_500_000_000:
            paths[epoch] = path
    return paths


def free_gpus():
    result = subprocess.run(
        ['nvidia-smi', '--query-gpu=index,memory.free',
         '--format=csv,noheader,nounits'], text=True, capture_output=True,
        timeout=15, check=True)
    gpu_memory = []
    for line in result.stdout.splitlines():
        index, free = line.split(',')
        gpu_memory.append((int(index.strip()), int(free.strip())))
    return sorted(gpu_memory, key=lambda item: item[1], reverse=True)


def update_state(epoch, state, **extra):
    path = ROOT / 'states' / f'ep{epoch:04d}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps({'epoch': epoch, 'state': state,
                                     'time': time.strftime('%Y-%m-%d %H:%M:%S'),
                                     **extra}) + '\n')
    temporary.replace(path)


def valid_metrics(epoch):
    path = ROOT / f'ep{epoch:04d}' / 'metrics.json'
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    expected = str(CHECKPOINT_DIR / f'all_ViPTrack_ep{epoch:04d}.pth.tar')
    if (data.get('config') != CONFIG or data.get('checkpoint') != expected or
            data.get('sequences') != 76 or
            {domain: data.get('domains', {}).get(domain, {}).get('sequences')
             for domain in ('HSI-VIS', 'HSI-NIR', 'HSI-RedNIR')} !=
            {'HSI-VIS': 26, 'HSI-NIR': 30, 'HSI-RedNIR': 20}):
        return None
    return data


def write_summary():
    path = ROOT / 'summary.csv'
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['epoch', 'auc_all', 'auc_vis', 'auc_nir', 'auc_rednir',
                         'sequences', 'input_protocol'])
        for epoch in range(1, MAX_EPOCH + 1):
            metrics = valid_metrics(epoch)
            if metrics is None:
                continue
            writer.writerow([epoch, metrics['auc'],
                             metrics['domains']['HSI-VIS']['auc'],
                             metrics['domains']['HSI-NIR']['auc'],
                             metrics['domains']['HSI-RedNIR']['auc'],
                             metrics['sequences'], metrics['input_protocol']])
    temporary.replace(path)


def worker(epoch):
    checkpoint = checkpoints().get(epoch)
    if checkpoint is None:
        raise FileNotFoundError(f'Checkpoint ep{epoch:04d} unavailable')
    if valid_metrics(epoch) is not None:
        announce(f'ep{epoch:04d} already complete')
        return
    update_state(epoch, 'waiting_for_gpu', pid=os.getpid())
    announce(f'ep{epoch:04d} PID {os.getpid()} waiting for GPU memory')
    while True:
        try:
            candidates = free_gpus()
        except (subprocess.SubprocessError, OSError, ValueError) as error:
            announce(f'GPU query failed: {error}')
            time.sleep(30)
            continue
        for gpu, available in candidates:
            if available < MIN_FREE_MIB:
                continue
            lock_file = (ROOT / f'gpu{gpu}.lock').open('a+')
            try:
                fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                lock_file.close()
                continue
            # A fresh measurement protects against memory claimed since the
            # initial listing. The lock survives exec for the whole evaluator.
            if dict(free_gpus()).get(gpu, 0) < MIN_FREE_MIB:
                fcntl.flock(lock_file, fcntl.LOCK_UN)
                lock_file.close()
                continue
            os.set_inheritable(lock_file.fileno(), True)
            result_dir = ROOT / f'ep{epoch:04d}'
            result_dir.mkdir(parents=True, exist_ok=True)
            update_state(epoch, 'evaluating', pid=os.getpid(), gpu=gpu,
                         free_mib=available)
            announce(f'ep{epoch:04d} acquired GPU {gpu}; {available} MiB free')
            command = [str(PYTHON), '-u',
                       str(PROJECT / 'scripts/evaluate_hot2024_raw_epoch.py'),
                       '--checkpoint', str(checkpoint), '--config', CONFIG,
                       '--data-root', str(DATA_ROOT), '--manifest', str(MANIFEST),
                       '--result-dir', str(result_dir / 'predictions'),
                       '--metrics-file', str(result_dir / 'metrics.json')]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu),
                       OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                       OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
                       MPLCONFIGDIR='/var/tmp/zhouyiqing/mpl_dassp_hot2024')
            os.execvpe(str(PYTHON), command, env)
        time.sleep(25)


def controller():
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / 'logs').mkdir(exist_ok=True)
    with (ROOT / 'controller.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        available = checkpoints()
        if len(available) != MAX_EPOCH:
            raise RuntimeError(f'Expected 40 complete checkpoints, found {len(available)}')
        if len([line for line in MANIFEST.read_text().splitlines() if line.strip()]) != 76:
            raise RuntimeError('HOT2024 test manifest is incomplete')
        (ROOT / 'controller.pid').write_text(f'{os.getpid()}\n')
        active = {}
        completed = set()
        failed = set()
        attempts = {}
        for epoch in range(1, MAX_EPOCH + 1):
            if valid_metrics(epoch) is not None:
                completed.add(epoch)
                update_state(epoch, 'complete')
                continue
            label = f'ep{epoch:04d}'
            log_path = ROOT / 'logs' / f'{label}.stdout.log'
            log = log_path.open('w')
            process = subprocess.Popen(
                [sys.executable, '-u', str(Path(__file__).resolve()),
                 '--worker-epoch', str(epoch)], cwd=PROJECT, stdout=log,
                stderr=subprocess.STDOUT, start_new_session=True)
            log.close()
            active[epoch] = process
            announce(f'Started {label} worker PID {process.pid}')
        write_summary()
        announce(f'Workers open: {len(active)}; GPUs {free_gpus()}')
        while active:
            for epoch, process in list(active.items()):
                code = process.poll()
                if code is None:
                    continue
                del active[epoch]
                metrics = valid_metrics(epoch) if code == 0 else None
                if metrics is not None:
                    completed.add(epoch)
                    update_state(epoch, 'complete', auc=metrics['auc'])
                    write_summary()
                    announce(f'Completed ep{epoch:04d}: AUC {metrics["auc"]:.6f}; '
                             f'{len(completed)}/{MAX_EPOCH}')
                    continue
                attempts[epoch] = attempts.get(epoch, 0) + 1
                log_path = ROOT / 'logs' / f'ep{epoch:04d}.stdout.log'
                tail = log_path.read_text(errors='replace')[-3000:]
                announce(f'Failed ep{epoch:04d}: code {code}; '
                         f'attempt {attempts[epoch]}/3; tail {tail[-500:]}')
                if attempts[epoch] >= 3:
                    failed.add(epoch)
                    update_state(epoch, 'failed', exit_code=code)
                    continue
                time.sleep(10)
                log = log_path.open('a')
                active[epoch] = subprocess.Popen(
                    [sys.executable, '-u', str(Path(__file__).resolve()),
                     '--worker-epoch', str(epoch)], cwd=PROJECT, stdout=log,
                    stderr=subprocess.STDOUT, start_new_session=True)
                log.close()
                update_state(epoch, 'retrying', attempt=attempts[epoch])
            time.sleep(10)
        write_summary()
        announce(f'Finished: {len(completed)} complete, {len(failed)} failed')
        if failed:
            raise RuntimeError(f'Failed epochs: {sorted(failed)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker-epoch', type=int)
    args = parser.parse_args()
    if args.worker_epoch is None:
        controller()
    elif 1 <= args.worker_epoch <= MAX_EPOCH:
        worker(args.worker_epoch)
    else:
        parser.error('Worker epoch must be in 1..40')
