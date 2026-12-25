"""Evaluate each completed semantic checkpoint on all HOT2023 validation domains."""

import csv
import json
import os
import subprocess
import time
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
CONFIG = 'layerwise_hot2023_qwen_fixed_anchor_v1'
ROOT = PROJECT / 'output' / f'output_{CONFIG}'
CHECKPOINTS = ROOT / 'checkpoints' / 'train' / 'vipt' / CONFIG
EVAL = ROOT / 'epoch_eval_hot2023_validation' / 'seed0'
PYTHON = '/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python'


def free_gpus():
    query = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.free',
                            '--format=csv,noheader,nounits'], capture_output=True,
                           text=True, timeout=15, check=True)
    return sorted((tuple(map(int, line.split(','))) for line in query.stdout.splitlines()),
                  key=lambda pair: pair[1], reverse=True)


def write_summary():
    rows = []
    for epoch in range(1, 41):
        metrics = EVAL / f'ep{epoch:04d}' / 'metrics.json'
        if metrics.is_file():
            data = json.loads(metrics.read_text())
            rows.append((epoch, data['auc'], *(data['domains'][d]['auc'] for d in
                                               ('VIS', 'NIR', 'RedNIR'))))
    summary = EVAL / 'summary.csv'
    temporary = EVAL / 'summary.csv.tmp'
    with temporary.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('epoch', 'auc_all', 'auc_vis', 'auc_nir', 'auc_rednir'))
        writer.writerows(rows)
    temporary.replace(summary)


def main():
    EVAL.mkdir(parents=True, exist_ok=True)
    cache = PROJECT / 'cache' / 'qwen_hot2023_first_v1' / 'validation'
    expected = {'VIS': 46, 'NIR': 30, 'RedNIR': 11}
    while {domain: len(list((cache / domain).glob('*/*.json')))
           for domain in expected} != expected:
        print('Waiting for complete first-frame validation descriptions', flush=True)
        time.sleep(30)
    next_epoch = 1
    while next_epoch <= 40:
        result = EVAL / f'ep{next_epoch:04d}'
        metrics = result / 'metrics.json'
        checkpoint = CHECKPOINTS / f'all_ViPTrack_ep{next_epoch:04d}.pth.tar'
        if metrics.is_file():
            next_epoch += 1
            continue
        if not checkpoint.is_file() or checkpoint.stat().st_size < 1_500_000_000:
            time.sleep(30)
            continue
        size = checkpoint.stat().st_size
        time.sleep(10)
        if not checkpoint.is_file() or checkpoint.stat().st_size != size:
            continue
        try:
            candidates = free_gpus()
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            print(f'GPU query unavailable: {exc}', flush=True)
            time.sleep(30)
            continue
        available = [gpu for gpu, mib in candidates if mib >= 8500]
        if not available:
            time.sleep(30)
            continue
        gpu = available[0]
        result.mkdir(parents=True, exist_ok=True)
        command = [PYTHON, '-u', str(PROJECT / 'scripts/evaluate_hot2023_validation_epoch.py'),
                   '--checkpoint', str(checkpoint), '--config', CONFIG,
                   '--epoch', str(next_epoch), '--result-dir', str(result),
                   '--metrics-file', str(metrics)]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='1',
                   MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        print(f'ep{next_epoch:04d} evaluating on GPU {gpu}', flush=True)
        with (result / 'eval.stdout.log').open('a') as log:
            status = subprocess.run(command, cwd=PROJECT, env=env, stdout=log,
                                    stderr=subprocess.STDOUT).returncode
        if status or not metrics.is_file():
            print(f'ep{next_epoch:04d} evaluation failed (code {status}); retrying', flush=True)
            time.sleep(60)
            continue
        data = json.loads(metrics.read_text())
        if data.get('sequences') != 87 or data.get('config') != CONFIG:
            raise ValueError(f'Incomplete epoch evaluation: {metrics}')
        write_summary()
        print(f'ep{next_epoch:04d} AUC {data["auc"]:.6f}', flush=True)
        next_epoch += 1


if __name__ == '__main__':
    main()
