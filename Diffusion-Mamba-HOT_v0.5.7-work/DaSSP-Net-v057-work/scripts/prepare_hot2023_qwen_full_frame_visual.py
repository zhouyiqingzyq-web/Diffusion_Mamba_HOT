"""Cache frozen Qwen scene tokens for every native HOT2023 pseudo-color frame.

No target box, label, or future frame is read. The first-frame target-specific
text/ROI cache is prepared separately by prepare_hot2023_qwen_token_priors.py.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.models.vipt.semantic_cache import cache_path

FORMAT = 'qwen25vl_full_frame_visual_2x5_v1'
DOMAINS = ('VIS', 'NIR', 'RedNIR')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cached_ok(source, record_path):
    token_path = record_path.with_suffix('.visual.npz')
    if not record_path.is_file() or not token_path.is_file():
        return False
    record = json.loads(record_path.read_text(encoding='utf-8'))
    if (record.get('format') != FORMAT or record.get('token_file') != token_path.name or
            record.get('source_sha256') != digest(source)):
        raise ValueError(f'Stale Qwen scene cache: {record_path}')
    with np.load(token_path, allow_pickle=False) as saved:
        values = np.asarray(saved['visual'], dtype=np.float32)
    if values.shape != (10, 2048) or not np.isfinite(values).all():
        raise ValueError(f'Invalid Qwen scene cache: {token_path}')
    return True


def visual_tokens(agent, source):
    with Image.open(source) as opened:
        image = opened.convert('RGB').resize((224, 224), Image.Resampling.BICUBIC)
    inputs = agent.processor.image_processor(images=image, return_tensors='pt')
    vision = agent.model.visual
    with torch.inference_mode():
        values = vision(inputs['pixel_values'].to(
            agent.model.device, dtype=next(vision.parameters()).dtype),
            grid_thw=inputs['image_grid_thw'].to(agent.model.device)).float()
        side = int(values.shape[0] ** 0.5)
        if side * side != values.shape[0]:
            raise ValueError(f'Unexpected Qwen vision grid: {tuple(values.shape)}')
        grid = values.T.reshape(1, values.shape[-1], side, side)
        # Ten spatial scene tokens preserve more structure than a single mean.
        tokens = F.adaptive_avg_pool2d(grid, (2, 5)).flatten(2).transpose(1, 2)[0]
    result = tokens.cpu().numpy().astype(np.float16)
    if result.shape != (10, 2048) or not np.isfinite(result).all():
        raise ValueError(f'Invalid Qwen full-frame tokens: {source}')
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=None)
    parser.add_argument('--dataset', choices=('hot2023', 'imec16'), default='hot2023')
    parser.add_argument('--output', type=Path, default=Path(
        'cache/qwen_hot2023_full_frame_visual_v1'))
    parser.add_argument('--qwen-code', type=Path, default=Path(
        '/data/zhouyiqing/tmp/Qwen-DasspNet'))
    parser.add_argument('--model', type=Path, default=Path(
        '/data/zhouyiqing/tmp/Qwen-DasspNet/weights/Qwen2.5-VL-3B-Instruct'))
    parser.add_argument('--split', choices=('training', 'validation', 'test'), required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()
    if args.limit < 0:
        raise ValueError('--limit must be nonnegative')
    if (args.dataset == 'hot2023' and args.split == 'test' or
            args.dataset == 'imec16' and args.split != 'test'):
        parser.error('HOT2023 supports training/validation; IMEC16 supports test')
    if args.data is None:
        args.data = Path('/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data') / (
            'HOT2023' if args.dataset == 'hot2023' else 'IMEC16Dataset')

    sources = []
    if args.dataset == 'hot2023':
        for domain in DOMAINS:
            folder = args.data / args.split / f'HSI-{domain}-FalseColor'
            hsi_folder = args.data / args.split / f'HSI-{domain}'
            if not folder.is_dir() or not hsi_folder.is_dir():
                raise FileNotFoundError(f'{folder} or {hsi_folder}')
            for sequence in sorted(path for path in hsi_folder.iterdir() if path.is_dir()):
                rgb_frames = sorted((folder / sequence.name).glob('*.jpg'))
                hsi_frames = sorted(sequence.glob('*.png'))
                if not rgb_frames or len(rgb_frames) != len(hsi_frames):
                    raise ValueError(f'Unaligned HOT2023 frames: {sequence}')
                sources.extend(rgb_frames)
    else:
        folder = args.data / 'test'
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        for sequence in sorted(path for path in folder.iterdir() if path.is_dir()):
            sources.extend(sorted((sequence / 'HSI-FalseColor').glob('*.jpg')))
    if args.limit:
        sources = sources[:args.limit]
    pending = []
    for source in sources:
        record = cache_path(args.output, source)
        if not cached_ok(source, record):
            if record.exists() or record.with_suffix('.visual.npz').exists():
                raise ValueError(f'Incomplete Qwen scene cache: {record}')
            pending.append((source, record))
    print(f'{args.split}: {len(sources)} frames; {len(pending)} uncached', flush=True)
    if not pending:
        return

    sys.path.insert(0, str(args.qwen_code))
    from qwen_dassptrack.semantic import QwenSemanticAgent
    agent = QwenSemanticAgent(str(args.model), args.device)
    for index, (source, record) in enumerate(pending, 1):
        visual = visual_tokens(agent, source)
        token_path = record.with_suffix('.visual.npz')
        record.parent.mkdir(parents=True, exist_ok=True)
        temp_token = token_path.with_suffix('.npz.tmp')
        with temp_token.open('wb') as handle:
            np.savez_compressed(handle, visual=visual)
        temp_token.replace(token_path)
        payload = {
            'format': FORMAT, 'source_sha256': digest(source),
            'token_file': token_path.name,
            'source': str(source), 'model': str(args.model),
            'input': 'native pseudo-color RGB resized to 224x224; no box or HSI',
        }
        temp_record = record.with_suffix('.json.tmp')
        temp_record.write_text(json.dumps(payload, ensure_ascii=False) + '\n', encoding='utf-8')
        temp_record.replace(record)
        if index == 1 or index % 100 == 0 or index == len(pending):
            print(f'[{index}/{len(pending)}] {source}', flush=True)


if __name__ == '__main__':
    main()
