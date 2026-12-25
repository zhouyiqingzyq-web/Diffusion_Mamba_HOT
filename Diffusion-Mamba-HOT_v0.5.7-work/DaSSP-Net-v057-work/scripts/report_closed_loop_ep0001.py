"""Paired IMEC16 comparison of the first closed-loop checkpoint and its initializer."""

import json
from pathlib import Path

import numpy as np

from report_multi_template_memory_ablation import diagnose
from summarize_spatiotemporal_epochs import read_epoch


PROJECT = Path(__file__).resolve().parents[1]
DATA = Path('/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/IMEC16Dataset/test')
OLD_OUTPUT = PROJECT / 'output_multi_template_ordered_rgb_bgr_ep20_init_eff32_in8_acc4'
NEW_OUTPUT = PROJECT / 'output_multi_template_closed_loop_rgb_ep07_init_eff32_in8_acc4'
OLD = OLD_OUTPUT / 'epoch_eval_imec16/seed0/ep0007'
NEW = NEW_OUTPUT / 'epoch_eval_imec16/seed0/ep0001'


def frame_diagnostics(directory, names, require_base_head=False):
    records = []
    head_agreements = []
    for name in sorted(names):
        path = directory / f'{name}.jsonl'
        sequence_records = [json.loads(line) for line in path.read_text().splitlines()]
        expected = len(np.loadtxt(DATA / name / 'HSI-FalseColor/groundtruth_rect.txt', ndmin=2)) - 1
        if len(sequence_records) != expected:
            raise ValueError(f'Incomplete frame diagnostics: {path}')
        records.extend(sequence_records)
        if require_base_head:
            predictions = np.loadtxt(NEW / 'predictions' / f'vis-{name}.txt', ndmin=2)
            if len(predictions) != expected + 1:
                raise ValueError(f'Incomplete box predictions for {name}')
            for record, generated in zip(sequence_records, predictions[1:]):
                base = np.asarray(record['base_head_bbox'], dtype=np.float64)
                left = np.maximum(generated[:2], base[:2])
                right = np.minimum(generated[:2] + generated[2:], base[:2] + base[2:])
                intersection = np.prod(np.maximum(right - left, 0))
                union = np.prod(generated[2:]) + np.prod(base[2:]) - intersection
                head_agreements.append(float(intersection / max(union, 1e-8)))
    absent = [item for item in records if item['search_target_coverage'] == 0]
    low = [item for item in records if item['iou'] < .1]
    in_crop = [item for item in records if item['search_target_coverage'] >= .9]
    result = {
        'tracked_frames': len(records),
        'low_iou_frames': len(low),
        'absent_search_frames': len(absent),
        'absent_search_score_median': float(np.median([item['best_score'] for item in absent]))
        if absent else None,
        'low_iou_with_target_in_crop': sum(item['search_target_coverage'] >= .9 for item in low),
    }
    if require_base_head:
        if any(item.get('base_head_iou') is None for item in records):
            raise ValueError('Missing same-crop base-head diagnostics')
        result['base_head_better_rate_in_crop'] = float(np.mean([
            item['base_head_iou'] > item['iou'] for item in in_crop]))
        result['base_minus_generated_mean_iou_in_crop'] = float(np.mean([
            item['base_head_iou'] - item['iou'] for item in in_crop]))
        result['base_head_rescues_low_iou'] = sum(
            item['base_head_iou'] > .5 for item in low)
        agreement = np.asarray(head_agreements)
        coverage = np.asarray([item['search_target_coverage'] for item in records])
        score = np.asarray([item['best_score'] for item in records])
        absent_mask = coverage == 0
        present_mask = coverage >= .9
        def separation_auc(values):
            missing, visible = values[absent_mask], values[present_mask]
            return float(((missing[:, None] < visible[None, :]).sum() +
                          .5 * (missing[:, None] == visible[None, :]).sum()) /
                         (len(missing) * len(visible)))
        result['absence_detection_auroc_from_head_agreement'] = separation_auc(agreement)
        result['absence_detection_auroc_from_score'] = separation_auc(score)
    return result


def main():
    names = {path.name for path in DATA.iterdir() if path.is_dir()}
    read_epoch(OLD / 'metrics.json', 7, names, 0,
               'deep_all_multi_template_ordered_rgb_bgr_ep20_init_eff32_in8_acc4')
    read_epoch(NEW / 'metrics.json', 1, names, 0,
               'deep_all_multi_template_closed_loop_rgb_ep07_init_eff32_in8_acc4')
    old = json.loads((OLD / 'metrics.json').read_text())
    new = json.loads((NEW / 'metrics.json').read_text())
    differences = np.array([new['per_sequence_auc'][name] - old['per_sequence_auc'][name]
                            for name in sorted(names)])
    rng = np.random.default_rng(0)
    bootstrap = differences[rng.integers(len(differences),
                                         size=(5000, len(differences)))].mean(axis=1)
    report = {
        'initializer_epoch': 7, 'closed_loop_epoch': 1,
        'initializer_auc': old['auc'], 'closed_loop_auc': new['auc'],
        'paired_auc_delta': float(differences.mean()),
        'paired_auc_delta_95_ci': np.quantile(bootstrap, [.025, .975]).tolist(),
        'better_sequences': int((differences > 0).sum()),
        'worse_sequences': int((differences < 0).sum()),
        'initializer_severe_drift_frame_rate': old['severe_drift_frame_rate'],
        'closed_loop_severe_drift_frame_rate': new['severe_drift_frame_rate'],
        'initializer_geometry': diagnose(OLD / 'predictions', 'predicted'),
        'closed_loop_geometry': diagnose(NEW / 'predictions', 'predicted'),
        'initializer_frames': frame_diagnostics(
            OLD_OUTPUT / 'diagnostics_ep0007_full/predictions/diagnostics', names),
        'closed_loop_frames': frame_diagnostics(
            NEW / 'predictions/diagnostics', names, require_base_head=True),
        'per_sequence_auc_delta': dict(zip(sorted(names), differences.tolist())),
    }
    target = NEW_OUTPUT / 'epoch_eval_imec16/seed0/comparison_ep0001_vs_init_ep0007.json'
    target.write_text(json.dumps(report, indent=2) + '\n')
    print(f'AUC {old["auc"]:.5f} -> {new["auc"]:.5f}; '
          f'paired delta {differences.mean():+.5f}; '
          f'search absent {report["initializer_geometry"]["search_target_absent_frames"]} -> '
          f'{report["closed_loop_geometry"]["search_target_absent_frames"]}')
    print(target)


if __name__ == '__main__':
    main()
