"""Re-track all IMEC25 epochs with zero box floor and evaluate boxes at 5x.

All workers start immediately. Waiting workers hold no CUDA allocation. One
IMEC25 evaluator per GPU may coexist with one HOT2024 evaluator when measured
free memory allows it; the two jobs have separate slot locks.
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

from schedule_hot2024_layerwise_epochs import free_gpus, announce
from summarize_imec25_layerwise_epochs import read_epoch


PROJECT = Path(__file__).resolve().parents[1]
PYTHON = Path('/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python')
CONFIG = 'deep_all_layerwise_spectral_query_vipt_init_1t4s_in4_noacc_fp32cross'
OUTPUT = PROJECT / 'output' / 'output_layerwise_spectral_query_vipt_init_1t4s_in4_noacc_fp32cross'
CHECKPOINT_DIR = OUTPUT / 'checkpoints' / 'train' / 'vipt' / CONFIG
DATA = Path('/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/IMEC25Dataset/test')
ROOT = OUTPUT / 'epoch_eval_imec25_scaled5_margin0' / 'seed0'
MIN_FREE_MIB = 5500
MAX_EPOCH = 40


def checkpoint_path(epoch):
    return CHECKPOINT_DIR / f'all_ViPTrack_ep{epoch:04d}.pth.tar'


def state(epoch, status, **fields):
    path = ROOT / 'states' / f'ep{epoch:04d}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps({'epoch': epoch, 'state': status,
                                     'time': time.strftime('%Y-%m-%d %H:%M:%S'),
                                     **fields}) + '\n')
    temporary.replace(path)


def validate(epoch, names):
    path = ROOT / f'ep{epoch:04d}' / 'metrics.json'
    if not path.is_file():
        return None
    try:
        metric = json.loads(path.read_text())
        if metric.get('box_clip_margin') != 0 or metric.get('metric_box_scale') != 5:
            raise ValueError(f'Wrong box protocol in {path}')
        return read_epoch(path, epoch, names, seed=0, config=CONFIG)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None


def write_summary(rows):
    path = ROOT / 'summary.csv'
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=(
            'epoch', 'auc', 'severe_drift_sequence_rate',
            'severe_drift_frame_rate', 'history_updates', 'sequences',
            'frames', 'seed'))
        writer.writeheader()
        writer.writerows(rows[epoch] for epoch in sorted(rows))
    temporary.replace(path)
    report = {'dataset': 'IMEC25 test', 'config': CONFIG, 'seed': 0,
              'box_clip_margin': 0, 'metric_box_scale': 5,
              'ground_truth': '5 * floor(raw IMEC25 annotation / 5)',
              'completed_epochs': sorted(rows),
              'results': [rows[epoch] for epoch in sorted(rows)]}
    if rows:
        report['best_completed_epoch'] = max(rows, key=lambda x: rows[x]['auc'])
    temporary = ROOT / 'summary.json.tmp'
    temporary.write_text(json.dumps(report, indent=2) + '\n')
    temporary.replace(ROOT / 'summary.json')


def worker(epoch):
    checkpoint = checkpoint_path(epoch)
    if not checkpoint.is_file() or checkpoint.stat().st_size < 1_500_000_000:
        raise FileNotFoundError(f'Incomplete checkpoint: {checkpoint}')
    state(epoch, 'waiting_for_gpu', pid=os.getpid())
    announce(f'IMEC25 ep{epoch:04d} PID {os.getpid()} waiting for GPU memory')
    while True:
        try:
            candidates = free_gpus()
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            announce(f'GPU query failed: {error}')
            time.sleep(25)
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
            try:
                current_free = dict(free_gpus()).get(gpu, 0)
            except (OSError, ValueError, subprocess.SubprocessError):
                current_free = 0
            if current_free < MIN_FREE_MIB:
                fcntl.flock(lock_file, fcntl.LOCK_UN)
                lock_file.close()
                continue
            os.set_inheritable(lock_file.fileno(), True)
            epoch_dir = ROOT / f'ep{epoch:04d}'
            (epoch_dir / 'predictions').mkdir(parents=True, exist_ok=True)
            state(epoch, 'evaluating', pid=os.getpid(), gpu=gpu,
                  free_mib=current_free)
            announce(f'IMEC25 ep{epoch:04d} acquired GPU {gpu}; '
                     f'{current_free} MiB free')
            command = [str(PYTHON), '-u',
                       str(PROJECT / 'tracking/test_hsi_mgpus_all.py'),
                       '--yaml_name', CONFIG, '--dataset_name', 'IMEC25',
                       '--data_path', str(DATA), '--model_path', str(checkpoint),
                       '--mode', 'sequential', '--threads', '1',
                       '--num_gpus', '1', '--head_policy', 'generated',
                       '--sample_ensemble', '1', '--seed', '0',
                       '--box_clip_margin', '0', '--metric_box_scale', '5',
                       '--result_dir', str(epoch_dir / 'predictions'),
                       '--metrics_file', str(epoch_dir / 'metrics.json')]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu),
                       OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                       OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
                       MPLCONFIGDIR='/var/tmp/zhouyiqing/mpl_dassp_imec25')
            os.execvpe(str(PYTHON), command, env)
        time.sleep(25)


def controller():
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / 'logs').mkdir(exist_ok=True)
    (ROOT / 'PROTOCOL.md').write_text(
        '# IMEC25 box evaluation: margin 0, scale 5\n\n'
        'Every checkpoint is rerun with `box_clip_margin=0`. Tracking remains in decoded '
        'image pixels; the saved prediction boxes are multiplied by 5 after tracking. '
        'Evaluation ground truth is `5 * floor(raw_mosaic_annotation / 5)` for each '
        '`[x,y,w,h]` field. Metrics use the same inclusive-coordinate IoU and '
        '21-threshold success AUC as `tracking/test_hsi_mgpus_all.py`. '
        'This differs from evaluating against raw mosaic annotations because '
        'the original floor operation is retained.\n')
    with (ROOT / 'controller.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        names = {path.name for path in DATA.iterdir() if path.is_dir()}
        if len(names) != 80:
            raise RuntimeError(f'Expected 80 IMEC25 test sequences, found {len(names)}')
        missing = [epoch for epoch in range(1, MAX_EPOCH + 1)
                   if not checkpoint_path(epoch).is_file()
                   or checkpoint_path(epoch).stat().st_size < 1_500_000_000]
        if missing:
            raise RuntimeError(f'Missing/incomplete checkpoints: {missing}')
        (ROOT / 'controller.pid').write_text(f'{os.getpid()}\n')
        active = {}
        rows = {}
        failed = set()
        attempts = {}
        for epoch in range(1, MAX_EPOCH + 1):
            result = validate(epoch, names)
            if result is not None:
                rows[epoch] = result
                state(epoch, 'complete', auc=result['auc'])
                continue
            log_path = ROOT / 'logs' / f'ep{epoch:04d}.stdout.log'
            with log_path.open('w') as stream:
                process = subprocess.Popen(
                    [sys.executable, '-u', str(Path(__file__).resolve()),
                     '--worker-epoch', str(epoch)], cwd=PROJECT, stdout=stream,
                    stderr=subprocess.STDOUT, start_new_session=True)
            active[epoch] = process
            announce(f'Started IMEC25 ep{epoch:04d} worker PID {process.pid}')
        write_summary(rows)
        announce(f'IMEC25 workers open: {len(active)}; GPUs {free_gpus()}')
        while active:
            for epoch, process in list(active.items()):
                code = process.poll()
                if code is None:
                    continue
                del active[epoch]
                result = validate(epoch, names) if code == 0 else None
                if result is not None:
                    rows[epoch] = result
                    state(epoch, 'complete', auc=result['auc'])
                    write_summary(rows)
                    announce(f'Completed IMEC25 ep{epoch:04d}: '
                             f'AUC {result["auc"]:.6f}; {len(rows)}/{MAX_EPOCH}')
                    continue
                attempts[epoch] = attempts.get(epoch, 0) + 1
                log_path = ROOT / 'logs' / f'ep{epoch:04d}.stdout.log'
                tail = log_path.read_text(errors='replace')[-1200:]
                announce(f'Failed IMEC25 ep{epoch:04d}: code {code}; '
                         f'attempt {attempts[epoch]}/3; {tail[-500:]}')
                if attempts[epoch] >= 3:
                    failed.add(epoch)
                    state(epoch, 'failed', exit_code=code)
                    continue
                time.sleep(10)
                with log_path.open('a') as stream:
                    active[epoch] = subprocess.Popen(
                        [sys.executable, '-u', str(Path(__file__).resolve()),
                         '--worker-epoch', str(epoch)], cwd=PROJECT,
                        stdout=stream, stderr=subprocess.STDOUT,
                        start_new_session=True)
                state(epoch, 'retrying', attempt=attempts[epoch])
            time.sleep(10)
        write_summary(rows)
        announce(f'IMEC25 finished: {len(rows)} complete, {len(failed)} failed')
        if failed:
            raise RuntimeError(f'Failed epochs: {sorted(failed)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker-epoch', type=int)
    arguments = parser.parse_args()
    if arguments.worker_epoch is None:
        controller()
    elif 1 <= arguments.worker_epoch <= MAX_EPOCH:
        worker(arguments.worker_epoch)
    else:
        parser.error('Worker epoch must be within 1..40')
