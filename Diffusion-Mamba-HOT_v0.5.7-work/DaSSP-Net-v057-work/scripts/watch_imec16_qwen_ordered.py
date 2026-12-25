"""Evaluate the first and validation-selected v4 checkpoints on IMEC16."""

import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.models.vipt.semantic_cache import load_token_priors


PROJECT = Path(__file__).resolve().parents[1]
CONFIG = 'layerwise_hot2023_qwen_ordered_ep9_v4'
ROOT = PROJECT / 'output' / f'output_{CONFIG}'
CHECKPOINTS = ROOT / 'checkpoints' / 'train' / 'vipt' / CONFIG
VALIDATION = ROOT / 'epoch_eval_hot2023_validation' / 'seed0'
DATA = Path('/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/IMEC16Dataset/test')
PYTHON = '/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python'


def verify_cache():
    sources = [sorted((sequence / 'HSI-FalseColor').glob('*.jpg'))[0]
               for sequence in sorted(DATA.iterdir()) if sequence.is_dir()]
    if len(sources) != 35:
        raise ValueError(f'Expected 35 IMEC16 first frames, got {len(sources)}')
    load_token_priors(PROJECT / 'cache/qwen_hot2023_token_priors_v2',
                      sources, 2048, 'cpu')
    print('Verified 35 first-frame Qwen token caches', flush=True)


def ready_checkpoint(epoch):
    checkpoint = CHECKPOINTS / f'all_ViPTrack_ep{epoch:04d}.pth.tar'
    try:
        info = checkpoint.stat()
        if info.st_size > 1_500_000_000 and time.time() - info.st_mtime >= 15:
            return checkpoint
    except FileNotFoundError:
        pass
    return None


def wait_for_checkpoint(epoch):
    while True:
        checkpoint = ready_checkpoint(epoch)
        if checkpoint:
            return checkpoint
        time.sleep(30)


def wait_for_gpu():
    while True:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=index,memory.free',
             '--format=csv,noheader,nounits'], capture_output=True, text=True,
            timeout=20, check=True)
        free = {int(parts[0]): int(parts[1]) for line in result.stdout.splitlines()
                if len(parts := [item.strip() for item in line.split(',')]) == 2}
        if free.get(0, 0) >= 14_000:
            return
        time.sleep(30)


def evaluate(epoch, checkpoint):
    result_dir = ROOT / f'imec16_test_ep{epoch:04d}'
    result_dir.mkdir(parents=True, exist_ok=True)
    metrics = result_dir / 'metrics.json'
    if metrics.exists():
        data = json.loads(metrics.read_text())
        if (data.get('config') == CONFIG and data.get('sequences') == 35 and
                Path(data.get('checkpoint', '')).resolve() == checkpoint.resolve()):
            print(f'IMEC16 epoch {epoch}: reusing AUC {data["auc"]:.6f}', flush=True)
            return
        raise ValueError(f'Stale IMEC16 metrics: {metrics}')
    wait_for_gpu()
    command = [PYTHON, '-u', 'tracking/test_hsi_mgpus_all.py',
               '--yaml_name', CONFIG, '--dataset_name', 'IMEC16',
               '--data_path', str(DATA), '--model_path', str(checkpoint),
               '--epoch', str(epoch), '--mode', 'sequential', '--threads', '1',
               '--num_gpus', '1', '--seed', '0', '--head_policy', 'generated',
               '--sample_ensemble', '1', '--box_clip_margin', '0',
               '--metric_box_scale', '1', '--result_dir',
               str(result_dir / 'predictions'), '--metrics_file', str(metrics)]
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES='0', OMP_NUM_THREADS='1',
                       MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    print(f'IMEC16 epoch {epoch}: started on GPU 0', flush=True)
    with (result_dir / 'eval.stdout.log').open('a') as stream:
        subprocess.run(command, cwd=PROJECT, env=environment,
                       stdout=stream, stderr=subprocess.STDOUT, check=True)
    data = json.loads(metrics.read_text())
    if data.get('config') != CONFIG or data.get('sequences') != 35:
        raise ValueError(f'Incomplete IMEC16 result: {metrics}')
    print(f'IMEC16 epoch {epoch}: AUC {data["auc"]:.6f}', flush=True)


def wait_for_best():
    summary = VALIDATION / 'summary.csv'
    while True:
        if summary.exists():
            with summary.open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            if len(rows) == 10 and {int(row['epoch']) for row in rows} == set(range(1, 11)):
                return max(rows, key=lambda row: float(row['auc_all']))
        time.sleep(30)


def main():
    verify_cache()
    print('Waiting for the first v4 checkpoint', flush=True)
    evaluate(1, wait_for_checkpoint(1))
    print('Waiting for all 10 HOT2023 validation evaluations', flush=True)
    best = wait_for_best()
    epoch = int(best['epoch'])
    print(f'Validation selected epoch {epoch} (AUC {float(best["auc_all"]):.6f})',
          flush=True)
    if epoch != 1:
        evaluate(epoch, wait_for_checkpoint(epoch))


if __name__ == '__main__':
    main()
