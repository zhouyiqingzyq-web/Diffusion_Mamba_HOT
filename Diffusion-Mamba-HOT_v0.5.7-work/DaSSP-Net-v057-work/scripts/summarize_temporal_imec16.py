"""Condense completed IMEC16 temporal runs into a paired three-seed report."""

import argparse
import json
from pathlib import Path

import numpy as np


def paired(runs, candidate, reference, rng):
    sequence_names = sorted(next(iter(runs.values()))['results'][reference]['per_sequence_auc'])
    by_seed = {}
    for seed, run in runs.items():
        current = run['results'][candidate]['per_sequence_auc']
        baseline = run['results'][reference]['per_sequence_auc']
        if set(current) != set(sequence_names) or set(baseline) != set(sequence_names):
            raise ValueError(f'Incomplete sequence data for seed {seed}')
        by_seed[seed] = {name: current[name] - baseline[name] for name in sequence_names}
    mean_delta = {name: float(np.mean([by_seed[seed][name] for seed in runs]))
                  for name in sequence_names}
    deltas = np.array([mean_delta[name] for name in sequence_names])
    samples = deltas[rng.integers(len(deltas), size=(10000, len(deltas)))].mean(axis=1)
    largest = sorted(mean_delta.items(), key=lambda item: item[1])
    excluding = [name for name in sequence_names if name not in ('forest', 'drive')]
    return {
        'auc_delta_by_seed': {seed: float(np.mean(list(values.values())))
                              for seed, values in by_seed.items()},
        'mean_paired_auc_delta': float(deltas.mean()),
        'descriptive_sequence_bootstrap_95_ci': np.quantile(samples, [.025, .975]).tolist(),
        'better_sequences': int((deltas > 0).sum()),
        'worse_sequences': int((deltas < 0).sum()),
        'mean_delta_excluding_forest_drive': float(np.mean([mean_delta[name]
                                                            for name in excluding])),
        'largest_losses': largest[:5],
        'largest_gains': largest[-5:][::-1],
        'per_sequence_three_seed_mean_delta': mean_delta,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path,
                        default=Path('output_temporal_imec16/comparison_seeds012.json'))
    parser.add_argument('--output', type=Path,
                        default=Path('output_temporal_imec16/summary_seeds012.json'))
    args = parser.parse_args()
    report = json.loads(args.input.read_text())
    runs = report['runs']
    if set(runs) != {'0', '1', '2'}:
        raise ValueError(f'Expected seeds 0, 1, 2; got {sorted(runs)}')
    names = ('dassp_baseline', 'original_residual', 'first_only',
             'history', 'history_state')
    for seed, run in runs.items():
        for name in names:
            result = run['results'][name]
            if result['sequences'] != 35 or result['frames'] != 16574:
                raise ValueError(f'Incomplete IMEC16 result: {seed}/{name}')
    models = {}
    for name in names:
        per_seed = {seed: {key: runs[seed]['results'][name][key]
                           for key in ('auc', 'severe_drift_sequence_rate',
                                       'severe_drift_frame_rate')} for seed in runs}
        models[name] = {
            'per_seed': per_seed,
            'three_seed_mean_auc': float(np.mean([v['auc'] for v in per_seed.values()])),
            'three_seed_mean_severe_drift_sequence_rate': float(np.mean([
                v['severe_drift_sequence_rate'] for v in per_seed.values()])),
            'three_seed_mean_severe_drift_frame_rate': float(np.mean([
                v['severe_drift_frame_rate'] for v in per_seed.values()])),
        }
    rng = np.random.default_rng(20261025)
    comparisons = {
        'history_minus_first_only': paired(runs, 'history', 'first_only', rng),
        'history_state_minus_first_only': paired(runs, 'history_state', 'first_only', rng),
        'history_state_minus_history': paired(runs, 'history_state', 'history', rng),
        'history_minus_dassp_baseline': paired(runs, 'history', 'dassp_baseline', rng),
        'history_state_minus_dassp_baseline': paired(runs, 'history_state',
                                                      'dassp_baseline', rng),
    }
    summary = {
        'dataset': 'IMEC16 test',
        'sequences': 35,
        'frames_per_seed': 16574,
        'seeds': [0, 1, 2],
        'severe_drift_definition': report['severe_drift_definition'],
        'models': models,
        'comparisons': comparisons,
        'bootstrap_note': 'Descriptive sequence resampling of per-sequence three-seed mean deltas; '
                          'not an independent-test significance claim.',
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + '\n')
    for name, item in models.items():
        print(f'{name}: AUC={item["three_seed_mean_auc"]:.4f}, '
              f'severe drift sequence rate={item["three_seed_mean_severe_drift_sequence_rate"]:.3f}')
    for name, item in comparisons.items():
        print(f'{name}: delta={item["mean_paired_auc_delta"]:+.4f}, '
              f'better={item["better_sequences"]}, worse={item["worse_sequences"]}')


if __name__ == '__main__':
    main()
