"""Summarize the existing tracker success AUC on all IMEC16 test sequences."""

import json
from pathlib import Path
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from tracking.test_hsi_mgpus_all import cal_iou, cal_success


DATA = Path('/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/IMEC16Dataset/test')
OUTPUT = PROJECT / 'output_imec16'
CONFIGS = (
    'deep_all_baseline',
    'deep_all_gmmt_target_reference_late_in32',
    'deep_all_gmmt_target_residual_track_in32',
)


def main():
    sequences = sorted(path.name for path in DATA.iterdir() if path.is_dir())
    scores = {}
    precision_20 = {}
    mean_overlap = {}
    for config in CONFIGS:
        meta = json.loads((OUTPUT / 'metrics' / f'{config}.json').read_text())
        if meta['sequences'] != len(sequences) or meta.get('dataset') != 'IMEC16':
            raise ValueError(f'Incomplete IMEC16 metrics: {config}')
        scores[config] = {}
        precision_20[config] = {}
        mean_overlap[config] = {}
        for sequence in sequences:
            gt_path = DATA / sequence / 'HSI-FalseColor' / 'groundtruth_rect.txt'
            prediction_path = OUTPUT / 'predictions' / config / f'vis-{sequence}.txt'
            gt = np.loadtxt(gt_path, dtype=np.float64).reshape(-1, 4)
            prediction = np.loadtxt(prediction_path, dtype=np.float64).reshape(-1, 4)
            if len(gt) != len(prediction):
                raise ValueError(f'Incomplete predictions: {config}/{sequence}')
            ious = [cal_iou(pred, target) for pred, target in zip(prediction, gt)]
            scores[config][sequence] = float(cal_success(ious).mean())
            centers_pred = prediction[:, :2] + prediction[:, 2:] / 2
            centers_gt = gt[:, :2] + gt[:, 2:] / 2
            errors = np.linalg.norm(centers_pred - centers_gt, axis=1)
            precision_20[config][sequence] = float(np.mean(errors <= 20))
            mean_overlap[config][sequence] = float(np.mean(ious))
        mean_auc = float(np.mean(list(scores[config].values())))
        if not np.isclose(mean_auc, meta['auc'], atol=1e-9):
            raise ValueError(f'AUC mismatch for {config}: {mean_auc} != {meta["auc"]}')

    baseline, reference, residual = CONFIGS
    summary = {
        'dataset': 'IMEC16 test',
        'sequences': len(sequences),
        'frames': int(sum(len(np.loadtxt(DATA / seq / 'HSI-FalseColor' /
                                          'groundtruth_rect.txt').reshape(-1, 4)) for seq in sequences)),
        'seed': 0,
        'metric': 'Mean per-sequence success AUC, 21 IoU thresholds from 0 to 1',
        'mean_auc': {name: float(np.mean(list(per_sequence.values())))
                     for name, per_sequence in scores.items()},
        'mean_precision_20px': {name: float(np.mean(list(per_sequence.values())))
                                for name, per_sequence in precision_20.items()},
        'mean_overlap': {name: float(np.mean(list(per_sequence.values())))
                         for name, per_sequence in mean_overlap.items()},
        'per_sequence_auc': scores,
        'per_sequence_precision_20px': precision_20,
        'per_sequence_mean_overlap': mean_overlap,
        'paired_differences': {
            'reference_minus_baseline': {seq: scores[reference][seq] - scores[baseline][seq]
                                         for seq in sequences},
            'residual_minus_baseline': {seq: scores[residual][seq] - scores[baseline][seq]
                                        for seq in sequences},
            'residual_minus_reference': {seq: scores[residual][seq] - scores[reference][seq]
                                         for seq in sequences},
        },
    }
    output_file = OUTPUT / 'metrics' / 'summary.json'
    output_file.write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({k: value for k, value in summary.items()
                      if k not in ('per_sequence_auc', 'per_sequence_precision_20px',
                                   'per_sequence_mean_overlap', 'paired_differences')}, indent=2))


if __name__ == '__main__':
    main()
