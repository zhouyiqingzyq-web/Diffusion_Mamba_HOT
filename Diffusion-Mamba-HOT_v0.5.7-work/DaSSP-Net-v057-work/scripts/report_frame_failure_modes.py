"""Summarize recorded search coverage, tracking errors, and score separation."""

import argparse
import json
from pathlib import Path

import numpy as np


def score_separation(good, bad):
    """Probability that a correctly localized frame scores above a bad frame."""
    if not good or not bad:
        return None
    bad_sorted = np.sort(np.asarray(bad))
    good = np.asarray(good)
    lower = np.searchsorted(bad_sorted, good, side='left')
    upper = np.searchsorted(bad_sorted, good, side='right')
    return float((lower + upper).sum() / (2 * len(good) * len(bad)))


def summary(rows):
    absent = [r for r in rows if r['search_target_coverage'] == 0]
    partial = [r for r in rows if 0 < r['search_target_coverage'] < .9]
    full = [r for r in rows if r['search_target_coverage'] >= .9]
    bad = [r for r in rows if r['iou'] < .1]
    good = [r for r in rows if r['iou'] >= .5]
    bad_inside = [r for r in bad if r['search_target_coverage'] >= .9]
    return {
        'tracked_frames': len(rows),
        'search_absent_frames': len(absent),
        'search_partial_frames': len(partial),
        'search_full_frames': len(full),
        'bad_iou_frames': len(bad),
        'good_iou_frames': len(good),
        'bad_iou_with_full_search_coverage': len(bad_inside),
        'score_separation_auc_good_vs_bad': score_separation(
            [r['best_score'] for r in good], [r['best_score'] for r in bad]),
        'median_score_bad_inside': (float(np.median([r['best_score'] for r in bad_inside]))
                                    if bad_inside else None),
        'median_score_search_absent': (float(np.median([r['best_score'] for r in absent]))
                                       if absent else None),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--diagnostics-dir', type=Path, required=True)
    parser.add_argument('--expected-sequences', type=int, default=35)
    parser.add_argument('--expected-frames', type=int, default=16539)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    files = sorted(args.diagnostics_dir.glob('*.jsonl'))
    if len(files) != args.expected_sequences:
        raise ValueError(f'Expected {args.expected_sequences} sequences, found {len(files)}')
    all_rows = []
    per_sequence = {}
    for file in files:
        rows = [json.loads(line) for line in file.read_text().splitlines()]
        per_sequence[file.stem] = summary(rows)
        all_rows.extend(rows)
    if len(all_rows) != args.expected_frames:
        raise ValueError(f'Expected {args.expected_frames} tracked frames, found {len(all_rows)}')
    report = {'overall': summary(all_rows), 'per_sequence': per_sequence}
    output = args.output or args.diagnostics_dir.parent.parent / 'failure_modes.json'
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['overall'], indent=2))
    print(f'Report: {output}')


if __name__ == '__main__':
    main()
