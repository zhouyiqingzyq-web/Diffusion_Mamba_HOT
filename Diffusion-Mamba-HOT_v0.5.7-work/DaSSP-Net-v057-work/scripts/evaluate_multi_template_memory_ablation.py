"""Run checkpoint-matched IMEC16 memory ablations in separate result trees."""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from summarize_spatiotemporal_epochs import read_epoch


PROJECT = Path(__file__).resolve().parents[1]
PYTHON = Path('/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python')
CONFIG = 'deep_all_multi_template_ordered_rgb_bgr_ep20_init_eff32_in8_acc4'
OUTPUT = PROJECT / 'output_multi_template_ordered_rgb_bgr_ep20_init_eff32_in8_acc4'
CHECKPOINTS = OUTPUT / 'checkpoints/train/vipt' / CONFIG
DATA = Path('/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/IMEC16Dataset/test')
ROOT = OUTPUT / 'memory_ablation_imec16' / 'seed0'
VARIANTS = tuple((history, query) for history in ('predicted', 'first_only')
                 for query in ('recurrent', 'reset')
                 if (history, query) != ('predicted', 'recurrent'))


def gpu_free_mib():
    output = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True)
    return [int(line) for line in output.splitlines()]


def validate(metric_path, epoch, names, history, query):
    if not metric_path.is_file():
        return False
    try:
        read_epoch(metric_path, epoch, names, 0, CONFIG)
        metric = json.loads(metric_path.read_text())
        diagnostics = metric['history_diagnostics'].values()
        expected_updates = (lambda item: item['tracked_frames'] if history == 'predicted'
                            else 0)
        return (metric.get('multi_template_history') == history and
                metric.get('multi_template_query') == query and
                all(item['history_updates'] == expected_updates(item)
                    for item in diagnostics))
    except (ValueError, KeyError, OSError, json.JSONDecodeError):
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', default='0,2')
    parser.add_argument('--min-free-mib', type=int, default=6500)
    parser.add_argument('--poll-seconds', type=int, default=20)
    args = parser.parse_args()
    gpus = [int(gpu) for gpu in args.gpus.split(',')]
    names = {path.name for path in DATA.iterdir() if path.is_dir()}
    if len(names) != 35 or len(gpus) != len(set(gpus)):
        raise ValueError('Expected 35 sequences and unique GPU indices')
    jobs = [(epoch, history, query) for epoch in (7, 20)
            for history, query in VARIANTS]
    jobs = [(epoch, history, query) for epoch, history, query in jobs
            if not validate(ROOT / f'{history}_{query}' / f'ep{epoch:04d}' /
                            'metrics.json', epoch, names, history, query)]
    print(f'Queued {len(jobs)} ablations', flush=True)
    active = {}
    while jobs or active:
        for gpu, (process, log, job, metric_path) in list(active.items()):
            code = process.poll()
            if code is None:
                continue
            log.close()
            del active[gpu]
            epoch, history, query = job
            if code or not validate(metric_path, epoch, names, history, query):
                raise RuntimeError(f'{job} failed with exit {code}; see {metric_path.parent / "stdout.log"}')
            metric = json.loads(metric_path.read_text())
            print(f'Finished {job} on GPU {gpu}: AUC {metric["auc"]:.5f}', flush=True)
        free = gpu_free_mib()
        for gpu in gpus:
            if not jobs or gpu in active or free[gpu] < args.min_free_mib:
                continue
            epoch, history, query = jobs.pop(0)
            job_dir = ROOT / f'{history}_{query}' / f'ep{epoch:04d}'
            (job_dir / 'predictions').mkdir(parents=True, exist_ok=True)
            metric_path = job_dir / 'metrics.json'
            log = (job_dir / 'stdout.log').open('w')
            env = os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='1',
                       MPLCONFIGDIR=f'/tmp/mpl_dassp_ablation_gpu{gpu}')
            command = [str(PYTHON), '-u', 'tracking/test_hsi_mgpus_all.py',
                       '--yaml_name', CONFIG, '--dataset_name', 'IMEC16',
                       '--data_path', str(DATA),
                       '--model_path', str(CHECKPOINTS / f'all_ViPTrack_ep{epoch:04d}.pth.tar'),
                       '--mode', 'sequential', '--threads', '1', '--num_gpus', '1',
                       '--head_policy', 'generated', '--sample_ensemble', '1', '--seed', '0',
                       '--multi_template_history', history, '--multi_template_query', query,
                       '--result_dir', str(job_dir / 'predictions'),
                       '--metrics_file', str(metric_path)]
            process = subprocess.Popen(command, cwd=PROJECT, env=env, stdout=log,
                                       stderr=subprocess.STDOUT)
            active[gpu] = (process, log, (epoch, history, query), metric_path)
            print(f'Started {(epoch, history, query)} on GPU {gpu}, PID {process.pid}', flush=True)
        if jobs or active:
            time.sleep(args.poll_seconds)
    print('All ablations validated', flush=True)


if __name__ == '__main__':
    main()
