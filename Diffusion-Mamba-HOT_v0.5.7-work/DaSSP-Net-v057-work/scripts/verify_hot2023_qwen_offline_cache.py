"""Check the frozen first-frame and per-frame Qwen caches before a v6 run."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.models.vipt.semantic_cache import cache_path, hsi_path


DOMAINS = ('VIS', 'NIR', 'RedNIR')
FRAME_FORMAT = 'qwen25vl_full_frame_visual_2x5_v1'


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_first(source, root):
    record_path = cache_path(root, source)
    record = json.loads(record_path.read_text(encoding='utf-8'))
    spectral = hsi_path(source)
    if (record.get('source_sha256') != sha256(source) or
            record.get('source_hsi_sha256') != sha256(spectral)):
        raise ValueError('First-frame source hash changed')
    token_path = record_path.with_suffix('.tokens.npz')
    if record.get('token_file') != token_path.name:
        raise ValueError('First-frame token filename changed')
    with np.load(token_path, allow_pickle=False) as saved:
        text = saved['text_tokens']
        mask = saved['text_mask']
        visual = saved['visual']
    if (text.shape != (48, 2048) or mask.shape != (48,) or
            visual.shape != (10, 2048) or not mask.any() or
            not np.isfinite(text).all() or not np.isfinite(visual).all()):
        raise ValueError('Invalid first-frame token shape or value')


def verify_frame(source, root):
    record_path = cache_path(root, source)
    record = json.loads(record_path.read_text(encoding='utf-8'))
    token_path = record_path.with_suffix('.visual.npz')
    if (record.get('format') != FRAME_FORMAT or
            record.get('source_sha256') != sha256(source) or
            record.get('token_file') != token_path.name):
        raise ValueError('Invalid frame cache metadata or source hash')
    with np.load(token_path, allow_pickle=False) as saved:
        visual = saved['visual']
    if visual.shape != (10, 2048) or not np.isfinite(visual).all():
        raise ValueError('Invalid frame visual token shape or value')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=None)
    parser.add_argument('--dataset', choices=('hot2023', 'imec16'), default='hot2023')
    parser.add_argument('--first-root', type=Path, default=Path(
        'cache/qwen_hot2023_token_priors_v2'))
    parser.add_argument('--frame-root', type=Path, default=Path(
        'cache/qwen_hot2023_full_frame_visual_v1'))
    parser.add_argument('--split', choices=('training', 'validation', 'test'), required=True)
    parser.add_argument('--limit', type=int, default=0,
                        help='Inspect the first N frames for a quick check; 0 checks all')
    args = parser.parse_args()
    if args.limit < 0:
        parser.error('--limit must be nonnegative')
    if (args.dataset == 'hot2023' and args.split == 'test' or
            args.dataset == 'imec16' and args.split != 'test'):
        parser.error('HOT2023 supports training/validation; IMEC16 supports test')
    if args.data is None:
        args.data = Path('/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data') / (
            'HOT2023' if args.dataset == 'hot2023' else 'IMEC16Dataset')

    failures = []
    counts = {'sequences': 0, 'frames': 0, 'first_ok': 0, 'frame_ok': 0}
    sources = []
    if args.dataset == 'hot2023':
        for domain in DOMAINS:
            folder = args.data / args.split / f'HSI-{domain}-FalseColor'
            hsi_folder = args.data / args.split / f'HSI-{domain}'
            if not folder.is_dir() or not hsi_folder.is_dir():
                raise FileNotFoundError(f'{folder} or {hsi_folder}')
            for hsi_sequence in sorted(path for path in hsi_folder.iterdir()
                                       if path.is_dir()):
                sequence = folder / hsi_sequence.name
                frames = sorted(sequence.glob('*.jpg'))
                if not frames:
                    failures.append(f'{sequence}: no JPEG frames')
                    continue
                try:
                    boxes = np.loadtxt(hsi_sequence / 'groundtruth_rect.txt',
                                       dtype=np.float32).reshape(-1, 4)
                    if len(boxes) != len(frames):
                        raise ValueError('Frame and target box counts differ')
                    if args.split == 'validation':
                        if bool((boxes[0, 2:] <= 0).any()):
                            raise ValueError('Evaluation first target box is invalid')
                        anchor = 0
                    else:
                        visible = np.flatnonzero((boxes[:, 2] > 0) & (boxes[:, 3] > 0))
                        if not len(visible):
                            raise ValueError('No visible training target')
                        anchor = int(visible[0])
                except (OSError, ValueError) as error:
                    failures.append(f'{sequence}: {error}')
                    continue
                counts['sequences'] += 1
                sources.extend((source, index == anchor)
                               for index, source in enumerate(frames))
    else:
        folder = args.data / 'test'
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        for sequence in sorted(path for path in folder.iterdir() if path.is_dir()):
            frames = sorted((sequence / 'HSI-FalseColor').glob('*.jpg'))
            if not frames:
                failures.append(f'{sequence}: no JPEG frames')
                continue
            counts['sequences'] += 1
            sources.extend((source, index == 0)
                           for index, source in enumerate(frames))
    if args.limit:
        sources = sources[:args.limit]
    for source, is_first in sources:
        counts['frames'] += 1
        if is_first:
            try:
                verify_first(source, args.first_root)
                counts['first_ok'] += 1
            except (OSError, KeyError, ValueError, json.JSONDecodeError) as error:
                failures.append(f'{source}: first prior: {error}')
        try:
            verify_frame(source, args.frame_root)
            counts['frame_ok'] += 1
        except (OSError, KeyError, ValueError, json.JSONDecodeError) as error:
            failures.append(f'{source}: frame prior: {error}')
    print(json.dumps({**counts, 'failed': len(failures),
                      'examples': failures[:20]}, ensure_ascii=False, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
