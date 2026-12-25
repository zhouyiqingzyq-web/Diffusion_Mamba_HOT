"""Prepare fixed Qwen first-frame tokens for the IMEC16 test protocol.

Reuse HOT2023 validation tokens only when the first pseudo-color frame, HSI
frame and target box are identical. Generate the remaining sequence from its
own annotated first frame. No later IMEC16 frames are sent to Qwen.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from prepare_hot2023_qwen_semantics import describe_with_retry
from prepare_hot2023_qwen_token_priors import visual_tokens


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path(
        '/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/IMEC16Dataset/test'))
    parser.add_argument('--cache', type=Path, default=Path(
        'cache/qwen_hot2023_token_priors_v2'))
    parser.add_argument('--hot2023', type=Path, default=Path(
        '/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/HOT2023/validation'))
    parser.add_argument('--qwen-code', type=Path, default=Path(
        '/data/zhouyiqing/tmp/Qwen-DasspNet'))
    parser.add_argument('--model', type=Path, default=Path(
        '/data/zhouyiqing/tmp/Qwen-DasspNet/weights/Qwen2.5-VL-3B-Instruct'))
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()

    sequences = sorted(path for path in args.data.iterdir() if path.is_dir())
    if len(sequences) != 35:
        raise ValueError(f'Expected 35 IMEC16 test sequences, found {len(sequences)}')
    pending = []
    reused = 0
    for sequence in sequences:
        images = sorted((sequence / 'HSI-FalseColor').glob('*.jpg'))
        hsi_frames = sorted((sequence / 'HSI').glob('*.png'))
        boxes = np.loadtxt(sequence / 'HSI-FalseColor' / 'groundtruth_rect.txt',
                           dtype=np.float64).reshape(-1, 4)
        if (not images or len(images) != len(hsi_frames) or len(images) != len(boxes)
                or [p.stem for p in images] != [p.stem for p in hsi_frames]
                or (boxes[0, 2:] <= 0).any()):
            raise ValueError(f'Invalid IMEC16 first-frame alignment: {sequence}')
        source, hsi, box = images[0], hsi_frames[0], boxes[0]
        record = args.cache / 'IMEC16' / 'test' / sequence.name / f'{source.stem}.json'
        tokens = record.with_suffix('.tokens.npz')
        source_sha, hsi_sha = digest(source), digest(hsi)
        if record.exists() or tokens.exists():
            if not record.is_file() or not tokens.is_file():
                raise ValueError(f'Incomplete IMEC16 Qwen cache: {record}')
            saved = json.loads(record.read_text(encoding='utf-8'))
            if (saved.get('source_sha256') != source_sha or
                    saved.get('source_hsi_sha256') != hsi_sha or
                    not np.array_equal(saved.get('first_box_xywh'), box) or
                    saved.get('token_file') != tokens.name):
                raise ValueError(f'Stale IMEC16 Qwen cache: {record}')
            continue
        hot_source = args.hot2023 / 'HSI-VIS-FalseColor' / sequence.name / source.name
        hot_hsi = args.hot2023 / 'HSI-VIS' / sequence.name / hsi.name
        hot_record = (args.cache / 'validation' / 'VIS' / sequence.name /
                      f'{source.stem}.json')
        if (hot_source.is_file() and hot_hsi.is_file() and hot_record.is_file() and
                digest(hot_source) == source_sha and digest(hot_hsi) == hsi_sha):
            saved = json.loads(hot_record.read_text(encoding='utf-8'))
            hot_box = np.loadtxt(args.hot2023 / 'HSI-VIS' / sequence.name /
                                 'groundtruth_rect.txt', dtype=np.float64).reshape(-1, 4)[0]
            hot_tokens = hot_record.with_suffix('.tokens.npz')
            if (saved.get('source_sha256') == source_sha and
                    saved.get('source_hsi_sha256') == hsi_sha and
                    np.array_equal(hot_box, box) and
                    np.array_equal(saved.get('first_box_xywh'), box) and
                    saved.get('token_file') == hot_tokens.name and hot_tokens.is_file()):
                record.parent.mkdir(parents=True, exist_ok=True)
                payload = dict(saved, provenance=(
                    'Qwen2.5-VL tokens reused from byte-identical HOT2023 '
                    'validation first frame and matching target box'))
                payload['token_file'] = tokens.name
                tokens.symlink_to(hot_tokens.resolve())
                record.write_text(json.dumps(payload, ensure_ascii=False) + '\n',
                                  encoding='utf-8')
                reused += 1
                continue
        pending.append((source, hsi, box, record, tokens, source_sha, hsi_sha))

    print(f'IMEC16: {reused} exact-cache reuses, {len(pending)} Qwen generations',
          flush=True)
    if not pending:
        return
    sys.path.insert(0, str(args.qwen_code))
    from qwen_dassptrack.semantic import QwenSemanticAgent, Description
    agent = QwenSemanticAgent(str(args.model), args.device)
    for source, hsi, box, record, tokens, source_sha, hsi_sha in pending:
        bgr = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(source)
        image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        try:
            description = describe_with_retry(agent, image, box, 'VIS')
            description_status = 'parsed'
        except (json.JSONDecodeError, ValueError) as exc:
            description = Description('unidentified target', [], [], [],
                                      ['Qwen description schema invalid'])
            description_status = f'conservative_fallback: {type(exc).__name__}'
        pooled, text, mask = agent.embed_tokens(description.stable_text())
        visual = visual_tokens(agent, image, box)
        if (pooled.shape != (2048,) or text.shape != (48, 2048) or
                mask.shape != (48,) or visual.shape != (10, 2048) or
                not all(np.isfinite(a).all() for a in (pooled, text, visual))):
            raise ValueError(f'Invalid Qwen token output: {source}')
        record.parent.mkdir(parents=True, exist_ok=True)
        with tokens.with_suffix('.npz.tmp').open('wb') as handle:
            np.savez_compressed(handle, visual=visual.astype(np.float16),
                                text_tokens=text.astype(np.float16),
                                text_mask=mask.astype(bool))
        tokens.with_suffix('.npz.tmp').replace(tokens)
        payload = {'embedding': pooled.tolist(), 'description': description.__dict__,
                   'provenance': 'Qwen2.5-VL IMEC16 annotated first pseudo-color frame',
                   'source_sha256': source_sha, 'source_hsi_sha256': hsi_sha,
                   'first_box_xywh': box.tolist(),
                   'prompt_version': 'hot_first_frame_v2_448',
                   'description_status': description_status,
                   'token_file': tokens.name}
        record.with_suffix('.json.tmp').write_text(
            json.dumps(payload, ensure_ascii=False) + '\n', encoding='utf-8')
        record.with_suffix('.json.tmp').replace(record)
        print(f'Generated IMEC16 Qwen prior: {source}', flush=True)


if __name__ == '__main__':
    main()
