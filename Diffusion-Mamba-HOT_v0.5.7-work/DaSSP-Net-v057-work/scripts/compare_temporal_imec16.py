"""Paired IMEC16 full-sequence AUC and severe-drift comparison."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tracking.test_hsi_mgpus_all import cal_iou, cal_success


def evaluate(prediction_dir, dataset_dir):
    auc = {}
    severe = {}
    low_frames = 0
    total_frames = 0
    for sequence in sorted(path for path in dataset_dir.iterdir() if path.is_dir()):
        truth = np.loadtxt(sequence / 'HSI-FalseColor/groundtruth_rect.txt', ndmin=2)
        result_file = prediction_dir / f'vis-{sequence.name}.txt'
        if not result_file.is_file():
            raise FileNotFoundError(result_file)
        prediction = np.loadtxt(result_file, ndmin=2)
        if len(prediction) != len(truth):
            raise ValueError(f'Incomplete IMEC16 sequence: {result_file}: '
                             f'{len(prediction)} / {len(truth)}')
        overlap = np.array([cal_iou(pred, gt) for pred, gt in zip(prediction, truth)])
        auc[sequence.name] = float(cal_success(overlap).mean())
        low = overlap < 0.1
        severe[sequence.name] = bool(any(np.all(low[i:i + 3])
                                         for i in range(max(len(low) - 2, 0))))
        low_frames += int(low.sum())
        total_frames += len(low)
    return {'sequences': len(auc), 'frames': total_frames,
            'auc': float(np.mean(list(auc.values()))),
            'severe_drift_sequence_rate': float(np.mean(list(severe.values()))),
            'severe_drift_frame_rate': low_frames / total_frames,
            'per_sequence_auc': auc, 'per_sequence_severe_drift': severe}


def paired(current, reference, rng):
    names = sorted(reference['per_sequence_auc'])
    difference = np.array([current['per_sequence_auc'][name] -
                           reference['per_sequence_auc'][name] for name in names])
    bootstrap = difference[rng.integers(len(difference),
                                        size=(5000, len(difference)))].mean(axis=1)
    return {'auc_delta': float(difference.mean()),
            'paired_bootstrap_95_ci': np.quantile(bootstrap, [0.025, 0.975]).tolist(),
            'better_sequences': int((difference > 0).sum()),
            'worse_sequences': int((difference < 0).sum()),
            'severe_drift_sequence_rate_delta':
                current['severe_drift_sequence_rate'] - reference['severe_drift_sequence_rate'],
            'per_sequence_auc_delta': dict(zip(names, difference.tolist()))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', nargs='+', type=int, default=[0])
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'output_temporal_imec16/comparison.json')
    args = parser.parse_args()
    data_dir = Path('/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/IMEC16Dataset/test')
    old = ROOT / 'output_imec16/predictions'
    baseline = evaluate(old / 'deep_all_baseline', data_dir)
    rng = np.random.default_rng(0)
    runs = {}
    for seed in args.seeds:
        old_residual = old / ('deep_all_gmmt_target_residual_track_in32' if seed == 0
                              else f'residual_seed{seed}')
        results = {'dassp_baseline': baseline,
                   'original_residual': evaluate(old_residual, data_dir)}
        for variant in ('first_only', 'history', 'history_state'):
            results[variant] = evaluate(
                ROOT / f'output_temporal_imec16/seed{seed}/predictions/{variant}', data_dir)
        comparisons = {variant + '_minus_baseline': paired(results[variant], baseline, rng)
                       for variant in ('original_residual', 'first_only',
                                       'history', 'history_state')}
        comparisons.update({variant + '_minus_first_only': paired(results[variant],
                                 results['first_only'], rng)
                            for variant in ('history', 'history_state')})
        runs[str(seed)] = {'results': results, 'comparisons': comparisons}
        print('seed', seed, ' '.join(f'{name}: AUC={record["auc"]:.4f}, '
                                      f'drift={record["severe_drift_sequence_rate"]:.3f}'
                                      for name, record in results.items()))
    report = {'dataset': 'IMEC16 test', 'full_sequences': True,
              'severe_drift_definition': 'at least three consecutive frames with IoU < 0.1',
              'seeds': args.seeds, 'runs': runs}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
