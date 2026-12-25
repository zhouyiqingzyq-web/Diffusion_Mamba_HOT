"""Evaluate one HOT2023-trained ViPT epoch on all HOT2023 validation domains."""

import argparse
import json
import os
import statistics
import subprocess
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
PYTHON = Path('/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python')
DATA = Path('/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/HOT2023/validation')
DOMAINS = {'VIS': 46, 'NIR': 30, 'RedNIR': 11}


def evaluate(args):
    args.result_dir.mkdir(parents=True, exist_ok=True)
    per_domain = {}
    all_sequences = {}
    for domain, expected in DOMAINS.items():
        source = DATA / f'HSI-{domain}'
        names = {path.name for path in source.iterdir() if path.is_dir()}
        if len(names) != expected:
            raise ValueError(f'HOT2023 {domain}: expected {expected} sequences, got {len(names)}')
        domain_dir = args.result_dir / domain.lower()
        domain_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = domain_dir / 'metrics.json'
        metric = None
        if metrics_path.is_file():
            try:
                existing = json.loads(metrics_path.read_text())
                if (existing.get('config') == args.config and
                        Path(existing.get('checkpoint', '')).resolve() == args.checkpoint.resolve() and
                        existing.get('dataset') == 'HOT23VAL' and
                        existing.get('seed') == 0 and
                        existing.get('box_clip_margin') == 0 and
                        existing.get('metric_box_scale') == 1 and
                        existing.get('sequences') == expected and
                        set(existing.get('per_sequence_auc', {})) == names):
                    metric = existing
                    print(f'HOT2023 {domain}: reusing complete domain result', flush=True)
            except (OSError, ValueError, TypeError):
                pass
        if metric is None:
            command = [str(PYTHON), '-u', str(PROJECT / 'tracking/test_hsi_mgpus_all.py'),
                       '--yaml_name', args.config, '--dataset_name', 'HOT23VAL',
                       '--data_path', str(source), '--model_path', str(args.checkpoint),
                       '--epoch', str(args.epoch), '--mode', 'sequential',
                       '--threads', '1', '--num_gpus', '1', '--seed', '0',
                       '--head_policy', 'generated', '--sample_ensemble', '1',
                       '--box_clip_margin', '0', '--metric_box_scale', '1',
                       '--result_dir', str(domain_dir / 'predictions'),
                       '--metrics_file', str(metrics_path)]
            with (domain_dir / 'evaluator.stdout.log').open('w') as stream:
                subprocess.run(command, cwd=PROJECT, stdout=stream,
                               stderr=subprocess.STDOUT, check=True)
            metric = json.loads(metrics_path.read_text())
        if metric.get('sequences') != expected or set(metric.get('per_sequence_auc', {})) != names:
            raise ValueError(f'Incomplete HOT2023 {domain} evaluation')
        per_domain[domain] = {'sequences': expected, 'auc': metric['auc']}
        all_sequences.update({f'{domain}/{name}': score for name, score in
                              metric['per_sequence_auc'].items()})
        print(f'HOT2023 {domain}: {expected} sequences, AUC {metric["auc"]:.6f}', flush=True)
    summary = {'dataset': 'HOT2023', 'split': 'validation',
               'input_protocol': 'native FalseColor JPG + HSI mosaic PNG',
               'config': args.config, 'checkpoint': str(args.checkpoint),
               'epoch': args.epoch, 'seed': 0, 'box_clip_margin': 0,
               'sequences': len(all_sequences),
               'auc': statistics.mean(all_sequences.values()),
               'domains': per_domain, 'per_sequence_auc': all_sequences}
    tmp = args.metrics_file.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(summary, indent=2) + '\n')
    tmp.replace(args.metrics_file)
    print(f'HOT2023 all: {len(all_sequences)} sequences, AUC {summary["auc"]:.6f}',
          flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--epoch', type=int, required=True)
    parser.add_argument('--result-dir', type=Path, required=True)
    parser.add_argument('--metrics-file', type=Path, required=True)
    evaluate(parser.parse_args())
