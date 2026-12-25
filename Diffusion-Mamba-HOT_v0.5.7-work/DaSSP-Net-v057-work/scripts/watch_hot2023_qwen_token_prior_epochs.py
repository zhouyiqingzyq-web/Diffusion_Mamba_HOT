"""Evaluate each v2 checkpoint on HOT2023 validation once its cache is complete."""

import csv
import json
import os
import subprocess
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
CONFIG = 'layerwise_hot2023_qwen_token_prior_ep8_v2'
ROOT = PROJECT / 'output' / f'output_{CONFIG}'
CHECKPOINTS = ROOT / 'checkpoints' / 'train' / 'vipt' / CONFIG
EVAL = ROOT / 'epoch_eval_hot2023_validation' / 'seed0'
PYTHON = '/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python'


def write_summary():
    rows = []
    for epoch in range(1, 21):
        path = EVAL / f'ep{epoch:04d}' / 'metrics.json'
        if path.is_file():
            data = json.loads(path.read_text())
            if data.get('sequences') == 87 and data.get('config') == CONFIG:
                rows.append((epoch, data['auc'], *(data['domains'][d]['auc']
                             for d in ('VIS', 'NIR', 'RedNIR'))))
    tmp = EVAL / 'summary.csv.tmp'
    with tmp.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('epoch', 'auc_all', 'auc_vis', 'auc_nir', 'auc_rednir'))
        writer.writerows(rows)
    tmp.replace(EVAL / 'summary.csv')


def main():
    EVAL.mkdir(parents=True, exist_ok=True)
    cache = PROJECT / 'cache/qwen_hot2023_token_priors_v2/validation'
    expected = {'VIS': 46, 'NIR': 30, 'RedNIR': 11}
    while {d: len(list((cache / d).glob('*/*.json'))) for d in expected} != expected:
        print('Waiting for 87 HOT2023 validation Qwen token priors', flush=True)
        time.sleep(30)
    for epoch in range(1, 21):
        result = EVAL / f'ep{epoch:04d}'
        result.mkdir(parents=True, exist_ok=True)
        checkpoint = CHECKPOINTS / f'all_ViPTrack_ep{epoch:04d}.pth.tar'
        metrics = result / 'metrics.json'
        if metrics.is_file():
            data = json.loads(metrics.read_text())
            if data.get('config') == CONFIG and data.get('sequences') == 87:
                write_summary()
                continue
        while not checkpoint.is_file() or checkpoint.stat().st_size < 1_500_000_000:
            time.sleep(30)
        while time.time() - checkpoint.stat().st_mtime < 15:
            time.sleep(5)
        command = [PYTHON, '-u', str(PROJECT / 'scripts/evaluate_hot2023_validation_epoch.py'),
                   '--checkpoint', str(checkpoint), '--config', CONFIG,
                   '--epoch', str(epoch), '--result-dir', str(result),
                   '--metrics-file', str(metrics)]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='2', OMP_NUM_THREADS='1',
                   MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        print(f'Evaluating epoch {epoch} on GPU 2', flush=True)
        with (result / 'eval.stdout.log').open('a') as log:
            subprocess.run(command, cwd=PROJECT, env=env, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        data = json.loads(metrics.read_text())
        if data.get('config') != CONFIG or data.get('sequences') != 87:
            raise ValueError(f'Incomplete HOT2023 evaluation: {metrics}')
        write_summary()
        print(f'Epoch {epoch}: AUC {data["auc"]:.6f}', flush=True)


if __name__ == '__main__':
    main()
