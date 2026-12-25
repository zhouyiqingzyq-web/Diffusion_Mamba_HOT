#!/usr/bin/env python3
"""Prepare first-frame Qwen2.5-VL vectors for the current HOT2023 protocol.

The reference cache is reused only when the first HSI frame and annotated
target box match byte for byte / numerically. Remaining entries are generated
from this dataset's own pseudo-color first frame and box.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np


DOMAINS = ('VIS', 'NIR', 'RedNIR')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_boxes(path):
    boxes = np.loadtxt(path, dtype=np.float32).reshape(-1, 4)
    return boxes


def selected_frame(boxes, split):
    if split == 'validation':
        if (boxes[0, 2:] <= 0).any():
            raise ValueError('Evaluation first frame has no valid target box')
        return 0
    visible = np.flatnonzero((boxes[:, 2] > 0) & (boxes[:, 3] > 0))
    if not len(visible):
        raise ValueError('Training sequence has no visible target')
    return int(visible[0])


def describe_with_retry(agent, image, box, domain):
    """Retry truncated JSON with a larger deterministic output budget."""
    from qwen_dassptrack.semantic import Description
    from qwen_dassptrack.prompts import first_frame_prompt, first_frame_views
    try:
        return agent.describe(image, box, domain)
    except (json.JSONDecodeError, ValueError):
        views = first_frame_views(image, box)
        instruction = first_frame_prompt(domain, image.shape[1], image.shape[0], box)
        content = [{'type': 'image', 'image': view} for view in views]
        content.append({'type': 'text', 'text': instruction})
        inputs = agent.processor.apply_chat_template(
            [{'role': 'user', 'content': content}], tokenize=True,
            add_generation_prompt=True, return_dict=True, return_tensors='pt'
        ).to(agent.model.device)
        with agent.torch.inference_mode():
            result = agent.model.generate(**inputs, max_new_tokens=384, do_sample=False)
        response = agent.processor.batch_decode(
            result[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)[0]
        try:
            return Description.parse(response)
        except json.JSONDecodeError as exc:
            raise ValueError(f'Qwen description was not valid JSON after retry: {response[:1000]}') from exc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path(
        '/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/HOT2023'))
    parser.add_argument('--reference-data', type=Path, default=Path(
        '/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/HOTC2024'))
    parser.add_argument('--reference-cache', type=Path, default=Path(
        '/data/zhouyiqing/tmp/Qwen-DasspNet/cache/semantic_v2'))
    parser.add_argument('--reference-code', type=Path, default=Path(
        '/data/zhouyiqing/tmp/Qwen-DasspNet'))
    parser.add_argument('--model', type=Path, default=Path(
        '/data/zhouyiqing/tmp/Qwen-DasspNet/weights/Qwen2.5-VL-3B-Instruct'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=('training', 'validation'), required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--reuse-only', action='store_true')
    args = parser.parse_args()
    agent = None
    reused = generated = missing = 0
    for domain in DOMAINS:
        base = args.data / args.split / f'HSI-{domain}'
        for seq in sorted(p for p in base.iterdir() if p.is_dir()):
            boxes = read_boxes(seq / 'groundtruth_rect.txt')
            frame_id = selected_frame(boxes, args.split)
            hsi_frames = sorted(seq.glob('*.png'))
            rgb_frames = sorted((args.data / args.split /
                                 f'HSI-{domain}-FalseColor' / seq.name).glob('*.jpg'))
            if len(hsi_frames) != len(boxes) or len(rgb_frames) != len(boxes):
                raise ValueError(f'Frame/box alignment failed: {seq}')
            rgb_path = rgb_frames[frame_id]
            output = args.output / args.split / domain / seq.name / f'{rgb_path.stem}.json'
            source_sha = digest(rgb_path)
            if output.is_file():
                old = json.loads(output.read_text(encoding='utf-8'))
                if old.get('source_sha256') == source_sha:
                    continue
                raise ValueError(f'Existing semantic cache is stale: {output}')
            record = None
            for ref_split in ('training', 'validation'):
                ref_seq = args.reference_data / ref_split / f'HSI-{domain}' / seq.name
                ref_cache = args.reference_cache / ref_split / domain / f'{seq.name}.json'
                if not ref_seq.is_dir() or not ref_cache.is_file():
                    continue
                ref_boxes = read_boxes(ref_seq / 'groundtruth_rect.txt')
                ref_frames = sorted(ref_seq.glob('*.png'))
                if (not ref_frames or not np.array_equal(boxes[frame_id], ref_boxes[0]) or
                        digest(hsi_frames[frame_id]) != digest(ref_frames[0])):
                    continue
                candidate = json.loads(ref_cache.read_text(encoding='utf-8'))
                if candidate.get('prompt_version') != 'hot_first_frame_v2_448':
                    continue
                record = {'embedding': candidate['embedding'],
                          'description': candidate['description'],
                          'provenance': f'Qwen2.5-VL matching HOTC2024 {ref_split} first frame',
                          'source_sha256': source_sha,
                          'source_hsi_sha256': digest(hsi_frames[frame_id]),
                          'first_box_xywh': boxes[frame_id].tolist(),
                          'prompt_version': candidate['prompt_version']}
                reused += 1
                break
            if record is None:
                if args.reuse_only:
                    missing += 1
                    print(f'MISSING {args.split}/{domain}/{seq.name}', flush=True)
                    continue
                if agent is None:
                    sys.path.insert(0, str(args.reference_code))
                    from qwen_dassptrack.semantic import QwenSemanticAgent
                    from qwen_dassptrack.prompts import PROMPT_VERSION
                    agent = QwenSemanticAgent(str(args.model), args.device)
                image = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
                if image is None:
                    raise FileNotFoundError(rgb_path)
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                started = time.perf_counter()
                description = describe_with_retry(agent, image, boxes[frame_id], domain)
                embedding = agent.embed(description.stable_text())
                record = {'embedding': embedding.tolist(),
                          'description': description.__dict__,
                          'provenance': 'Qwen2.5-VL HOT2023 first pseudo-color frame',
                          'source_sha256': source_sha,
                          'source_hsi_sha256': digest(hsi_frames[frame_id]),
                          'first_box_xywh': boxes[frame_id].tolist(),
                          'prompt_version': PROMPT_VERSION,
                          'generation_seconds': time.perf_counter() - started}
                generated += 1
            vector = np.asarray(record['embedding'], dtype=np.float32)
            if vector.shape != (2048,) or not np.isfinite(vector).all():
                raise ValueError(f'Invalid Qwen2.5-VL embedding: {seq}')
            output.parent.mkdir(parents=True, exist_ok=True)
            tmp = output.with_suffix('.tmp')
            tmp.write_text(json.dumps(record, ensure_ascii=False), encoding='utf-8')
            tmp.replace(output)
            print(f'READY {args.split}/{domain}/{seq.name}: {record["provenance"]}', flush=True)
    print(f'reused={reused} generated={generated} missing={missing}', flush=True)
    if missing:
        raise RuntimeError(f'{missing} first-frame descriptions still need Qwen generation')


if __name__ == '__main__':
    main()
