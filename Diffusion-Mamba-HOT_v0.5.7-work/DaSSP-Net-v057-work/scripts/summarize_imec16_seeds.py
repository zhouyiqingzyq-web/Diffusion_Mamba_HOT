"""Check residual tracker sensitivity to one-step sampling noise on IMEC16."""

import json
from pathlib import Path
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from tracking.test_hsi_mgpus_all import cal_iou, cal_success


DATA = Path('/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/IMEC16Dataset/test')
OUTPUT = PROJECT / 'output_imec16'


def main():
    base = json.loads((OUTPUT / 'metrics' / 'summary.json').read_text())
    sequences = sorted(base['per_sequence_auc']['deep_all_baseline'])
    model = 'deep_all_gmmt_target_residual_track_in32'
    per_seed = {'0': base['per_sequence_auc'][model]}
    for seed in (1, 2):
        meta = json.loads((OUTPUT / 'metrics' / f'residual_seed{seed}.json').read_text())
        if meta['dataset'] != 'IMEC16' or meta['sequences'] != len(sequences) or meta['seed'] != seed:
            raise ValueError(f'Incomplete seed {seed} metrics')
        scores = {}
        for sequence in sequences:
            gt = np.loadtxt(DATA / sequence / 'HSI-FalseColor' /
                            'groundtruth_rect.txt').reshape(-1, 4)
            pred = np.loadtxt(OUTPUT / 'predictions' / f'residual_seed{seed}' /
                              f'vis-{sequence}.txt').reshape(-1, 4)
            if len(gt) != len(pred):
                raise ValueError(f'Incomplete seed {seed}/{sequence} predictions')
            scores[sequence] = float(cal_success([
                cal_iou(box, target) for box, target in zip(pred, gt)]).mean())
        if not np.isclose(np.mean(list(scores.values())), meta['auc'], atol=1e-9):
            raise ValueError(f'Seed {seed} AUC mismatch')
        per_seed[str(seed)] = scores

    baseline = base['per_sequence_auc']['deep_all_baseline']
    per_sequence_mean = {seq: float(np.mean([per_seed[str(seed)][seq]
                                             for seed in (0, 1, 2)])) for seq in sequences}
    per_sequence_range = {seq: float(np.ptp([per_seed[str(seed)][seq]
                                             for seed in (0, 1, 2)])) for seq in sequences}
    paired = np.array([per_sequence_mean[seq] - baseline[seq] for seq in sequences])
    rng = np.random.default_rng(20261025)
    resamples = rng.choice(paired, size=(10000, len(paired)), replace=True).mean(axis=1)
    summary = {
        'dataset': 'IMEC16 test',
        'sequences': len(sequences),
        'frames_per_seed': base['frames'],
        'residual_auc_by_seed': {str(seed): float(np.mean(list(per_seed[str(seed)].values())))
                                 for seed in (0, 1, 2)},
        'baseline_auc': base['mean_auc']['deep_all_baseline'],
        'residual_auc_three_seed_mean': float(np.mean(list(per_sequence_mean.values()))),
        'three_seed_mean_minus_baseline': float(paired.mean()),
        'descriptive_sequence_bootstrap_95pct': np.quantile(resamples, [0.025, 0.975]).tolist(),
        'sequences_better_than_baseline_by_seed': {
            str(seed): sum(per_seed[str(seed)][seq] > baseline[seq] for seq in sequences)
            for seed in (0, 1, 2)},
        'per_sequence_auc_by_seed': per_seed,
        'per_sequence_three_seed_mean': per_sequence_mean,
        'per_sequence_range': per_sequence_range,
    }
    (OUTPUT / 'metrics' / 'seed_stability.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({k: v for k, v in summary.items()
                      if not k.startswith('per_sequence')}, indent=2))
    print('Largest seed ranges:', sorted(per_sequence_range.items(),
                                         key=lambda item: item[1], reverse=True)[:8])


if __name__ == '__main__':
    main()
