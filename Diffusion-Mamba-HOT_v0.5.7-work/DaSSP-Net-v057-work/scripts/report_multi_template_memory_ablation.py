"""Compare full-sequence memory ablations and reconstructed crop failures."""

import csv
import json
import math
from pathlib import Path

import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT / 'output_multi_template_ordered_rgb_bgr_ep20_init_eff32_in8_acc4'
DATA = Path('/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/IMEC16Dataset/test')
BASE = OUTPUT / 'epoch_eval_imec16' / 'seed0'
ABLATION = OUTPUT / 'memory_ablation_imec16' / 'seed0'


def crop(box, factor):
    x, y, w, h = box
    side = math.ceil(math.sqrt(w * h) * factor)
    left = round(x + w / 2 - side / 2)
    top = round(y + h / 2 - side / 2)
    return (left, top, left + side, top + side)


def intersects(rect, box):
    x, y, w, h = box
    return min(rect[2], x + w) > max(rect[0], x) and min(rect[3], y + h) > max(rect[1], y)


def diagnose(predictions, history):
    lost_search = 0
    selected_empty_templates = 0
    selected_empty_events = 0
    frames = 0
    for sequence in sorted(path for path in DATA.iterdir() if path.is_dir()):
        truth = np.loadtxt(sequence / 'HSI-FalseColor/groundtruth_rect.txt', ndmin=2)
        predicted = np.loadtxt(predictions / f'vis-{sequence.name}.txt', ndmin=2)
        if len(truth) != len(predicted):
            raise ValueError(f'Incomplete predictions for {sequence.name}')
        records = []
        for frame in range(1, len(truth)):
            frames += 1
            lost_search += not intersects(crop(predicted[frame - 1], 4.0), truth[frame])
            if history == 'predicted' and records:
                if len(records) == 1:
                    chosen = (0, records[0])
                else:
                    last = len(records) - 1
                    chosen = (records[round(last * .25)], records[round(last * .75)])
                empty = sum(1 for index in chosen if index and
                            not intersects(crop(predicted[index], 2.0), truth[index]))
                selected_empty_templates += empty
                selected_empty_events += empty > 0
            if history == 'predicted':
                records.append(frame)
                if len(records) > 256:
                    records = records[::2]
                    if records[-1] != frame:
                        records.append(frame)
    return {'tracked_frames': frames, 'search_target_absent_frames': int(lost_search),
            'search_target_absent_rate': lost_search / frames,
            'selected_empty_template_count': int(selected_empty_templates),
            'frames_with_empty_selected_template': int(selected_empty_events)}


def main():
    rows = []
    rng = np.random.default_rng(0)
    for epoch in (7, 20):
        baseline_path = BASE / f'ep{epoch:04d}'
        baseline = json.loads((baseline_path / 'metrics.json').read_text())
        for history, query in (('predicted', 'recurrent'), ('predicted', 'reset'),
                               ('first_only', 'recurrent'), ('first_only', 'reset')):
            path = (baseline_path if (history, query) == ('predicted', 'recurrent') else
                    ABLATION / f'{history}_{query}' / f'ep{epoch:04d}')
            metric_file = path / 'metrics.json'
            if not metric_file.is_file():
                continue
            metric = json.loads(metric_file.read_text())
            if metric.get('sequences') != 35:
                continue
            names = sorted(baseline['per_sequence_auc'])
            delta = np.array([metric['per_sequence_auc'][name] -
                              baseline['per_sequence_auc'][name] for name in names])
            bootstrap = delta[rng.integers(len(delta), size=(5000, len(delta)))].mean(axis=1)
            geometry = diagnose(path / 'predictions', history)
            rows.append({'epoch': epoch, 'history': history, 'query': query,
                         'auc': metric['auc'], 'auc_delta': float(delta.mean()),
                         'paired_ci_low': float(np.quantile(bootstrap, .025)),
                         'paired_ci_high': float(np.quantile(bootstrap, .975)),
                         'better_sequences': int((delta > 0).sum()),
                         'worse_sequences': int((delta < 0).sum()),
                         'severe_drift_frame_rate': metric['severe_drift_frame_rate'],
                         'severe_drift_sequence_rate': metric['severe_drift_sequence_rate'],
                         **geometry})
    ABLATION.mkdir(parents=True, exist_ok=True)
    (ABLATION / 'paired_report.json').write_text(json.dumps(rows, indent=2) + '\n')
    if rows:
        with (ABLATION / 'paired_report.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    for row in rows:
        print(f'ep{row["epoch"]:04d} {row["history"]}/{row["query"]}: '
              f'AUC={row["auc"]:.5f} delta={row["auc_delta"]:+.5f} '
              f'lost={row["search_target_absent_frames"]} '
              f'empty_history={row["frames_with_empty_selected_template"]}')


if __name__ == '__main__':
    main()
