"""Cache frozen Qwen first-frame descriptions, text tokens and ROI visual tokens.

All three outputs come from the HOT2023 frame used by this tracker. No later
frame or validation ground truth is read. The Qwen implementation is reused
from the local Qwen-DasspNet project, while this cache format is project-owned.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from prepare_hot2023_qwen_semantics import (DOMAINS, describe_with_retry,
                                            read_boxes, selected_frame)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def visual_crops(image, box):
    source = Image.fromarray(image).convert('RGB')
    x, y, w, h = map(float, box)
    cx, cy = x + w / 2, y + h / 2
    for factor in (1.0, 2.0):
        side = max(32.0, factor * max(w, h))
        yield source.crop((round(cx-side/2), round(cy-side/2),
                           round(cx+side/2), round(cy+side/2))).resize(
                               (224, 224), Image.Resampling.BICUBIC)


def visual_tokens(agent, image, box):
    rows = []
    with torch.inference_mode():
        for crop in visual_crops(image, box):
            inputs = agent.processor.image_processor(images=crop, return_tensors='pt')
            vision = agent.model.visual
            values = vision(inputs['pixel_values'].to(
                agent.model.device, dtype=next(vision.parameters()).dtype),
                grid_thw=inputs['image_grid_thw'].to(agent.model.device)).float()
            side = int(values.shape[0] ** 0.5)
            if side * side != values.shape[0]:
                raise ValueError(f'Unexpected Qwen vision token grid: {values.shape}')
            grid = values.T.reshape(1, values.shape[-1], side, side)
            pooled = F.adaptive_avg_pool2d(grid, (2, 2)).flatten(2).transpose(1, 2)[0]
            rows.append(torch.cat((values.mean(0, keepdim=True), pooled), dim=0))
    result = torch.cat(rows, dim=0).cpu().numpy().astype(np.float32)
    if result.shape != (10, 2048) or not np.isfinite(result).all():
        raise ValueError(f'Invalid Qwen visual prior: {result.shape}')
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path(
        '/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/HOT2023'))
    parser.add_argument('--output', type=Path, default=Path(
        'cache/qwen_hot2023_token_priors_v2'))
    parser.add_argument('--qwen-code', type=Path, default=Path(
        '/data/zhouyiqing/tmp/Qwen-DasspNet'))
    parser.add_argument('--model', type=Path, default=Path(
        '/data/zhouyiqing/tmp/Qwen-DasspNet/weights/Qwen2.5-VL-3B-Instruct'))
    parser.add_argument('--split', choices=('training', 'validation'), required=True)
    parser.add_argument('--device', default='cuda:3')
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()
    sys.path.insert(0, str(args.qwen_code))
    from qwen_dassptrack.semantic import QwenSemanticAgent, Description

    entries = []
    for domain in DOMAINS:
        for sequence in sorted((args.data / args.split / f'HSI-{domain}').iterdir()):
            if not sequence.is_dir():
                continue
            boxes = read_boxes(sequence / 'groundtruth_rect.txt')
            index = selected_frame(boxes, args.split)
            rgb_frames = sorted((args.data / args.split /
                                 f'HSI-{domain}-FalseColor' / sequence.name).glob('*.jpg'))
            hsi_frames = sorted(sequence.glob('*.png'))
            if len(rgb_frames) != len(boxes) or len(hsi_frames) != len(boxes):
                raise ValueError(f'Frame alignment failed: {sequence}')
            source = rgb_frames[index]
            record = args.output / args.split / domain / sequence.name / f'{source.stem}.json'
            tokens_file = record.with_suffix('.tokens.npz')
            entries.append((domain, boxes[index], source, hsi_frames[index], record, tokens_file))
    if args.limit:
        entries = entries[:args.limit]
    pending = []
    for item in entries:
        domain, box, source, hsi, record, tokens_file = item
        if record.is_file() and tokens_file.is_file():
            saved = json.loads(record.read_text())
            if (saved.get('source_sha256') == digest(source) and
                    saved.get('source_hsi_sha256') == digest(hsi)):
                with np.load(tokens_file) as data:
                    if (data['visual'].shape == (10, 2048) and
                            data['text_tokens'].shape == (48, 2048) and
                            data['text_mask'].shape == (48,) and
                            np.isfinite(data['visual']).all() and
                            np.isfinite(data['text_tokens']).all()):
                        continue
            raise ValueError(f'Stale or invalid Qwen token cache: {record}')
        if record.exists() or tokens_file.exists():
            raise ValueError(f'Incomplete Qwen token cache: {record}')
        pending.append(item)
    print(f'{args.split}: {len(entries)} sequences; {len(pending)} need Qwen', flush=True)
    if not pending:
        return
    agent = QwenSemanticAgent(str(args.model), args.device)
    for count, (domain, box, source, hsi, record, tokens_file) in enumerate(pending, 1):
        bgr = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(source)
        image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        try:
            description = describe_with_retry(agent, image, box, domain)
            description_status = 'parsed'
        except (json.JSONDecodeError, ValueError) as exc:
            # Keep the target crop's vision evidence, but never invent a class
            # when the frozen teacher violates its requested JSON schema.
            description = Description('unidentified target', [], [], [],
                                      ['Qwen description schema invalid'])
            description_status = f'conservative_fallback: {type(exc).__name__}'
            print(f'Qwen description fallback: {source}: {exc}', flush=True)
        pooled, text_tokens, text_mask = agent.embed_tokens(description.stable_text())
        visual = visual_tokens(agent, image, box)
        if (pooled.shape != (2048,) or text_tokens.shape != (48, 2048) or
                text_mask.shape != (48,) or not np.isfinite(pooled).all()):
            raise ValueError(f'Invalid Qwen text prior: {source}')
        record.parent.mkdir(parents=True, exist_ok=True)
        payload = {'embedding': pooled.tolist(), 'description': description.__dict__,
                   'provenance': 'Qwen2.5-VL HOT2023 exact first pseudo-color frame',
                   'source_sha256': digest(source),
                   'source_hsi_sha256': digest(hsi),
                   'first_box_xywh': np.asarray(box).tolist(),
                   'prompt_version': 'hot_first_frame_v2_448',
                   'description_status': description_status,
                   'token_file': tokens_file.name}
        temp_tokens = tokens_file.with_suffix('.npz.tmp')
        with temp_tokens.open('wb') as handle:
            np.savez_compressed(handle, visual=visual.astype(np.float16),
                                text_tokens=text_tokens.astype(np.float16),
                                text_mask=text_mask.astype(bool))
        temp_tokens.replace(tokens_file)
        temp_record = record.with_suffix('.json.tmp')
        temp_record.write_text(json.dumps(payload, ensure_ascii=False) + '\n')
        temp_record.replace(record)
        print(f'[{count}/{len(pending)}] {args.split}/{domain}/{source.parent.name}', flush=True)


if __name__ == '__main__':
    main()
