"""Strict, first-frame-only frozen Qwen vector cache for HSI tracking."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def cache_path(root, image_path):
    image_path = Path(image_path)
    if (image_path.parent.name == 'HSI-FalseColor' and
            image_path.parent.parent.parent.name == 'test' and
            image_path.parent.parent.parent.parent.name == 'IMEC16Dataset'):
        return (Path(root) / 'IMEC16' / 'test' / image_path.parent.parent.name /
                f'{image_path.stem}.json')
    domain_part = image_path.parent.parent.name
    if not (domain_part.startswith('HSI-') and domain_part.endswith('-FalseColor')):
        raise ValueError(f'Expected an HSI pseudo-color source frame: {image_path}')
    domain = domain_part[len('HSI-'):-len('-FalseColor')]
    split = image_path.parent.parent.parent.name
    if split not in ('training', 'validation') or domain not in ('VIS', 'NIR', 'RedNIR'):
        raise ValueError(f'Unrecognized HSI sequence path: {image_path}')
    return Path(root) / split / domain / image_path.parent.name / f'{image_path.stem}.json'


def hsi_path(image_path):
    image_path = Path(image_path)
    if (image_path.parent.name == 'HSI-FalseColor' and
            image_path.parent.parent.parent.name == 'test' and
            image_path.parent.parent.parent.parent.name == 'IMEC16Dataset'):
        return image_path.parent.parent / 'HSI' / f'{image_path.stem}.png'
    return Path(str(image_path).replace('-FalseColor', '').removesuffix('.jpg') + '.png')


def load_text_vectors(root, paths, dimension, device):
    vectors = []
    for path in paths:
        source = Path(path)
        record_path = cache_path(root, source)
        if not record_path.is_file():
            raise FileNotFoundError(f'First-frame Qwen cache missing: {record_path}')
        record = json.loads(record_path.read_text(encoding='utf-8'))
        if record.get('source_sha256') != hashlib.sha256(source.read_bytes()).hexdigest():
            raise ValueError(f'First-frame Qwen cache source changed: {source}')
        hsi = hsi_path(source)
        if not hsi.is_file() or record.get('source_hsi_sha256') != hashlib.sha256(
                hsi.read_bytes()).hexdigest():
            raise ValueError(f'First-frame Qwen cache HSI source changed: {hsi}')
        vector = np.asarray(record['embedding'], dtype=np.float32)
        if vector.shape != (dimension,) or not np.isfinite(vector).all():
            raise ValueError(f'Invalid frozen Qwen vector: {record_path}')
        vectors.append(torch.from_numpy(vector))
    return torch.stack(vectors).to(device=device, dtype=torch.float32)


def load_token_priors(root, paths, dimension, device, max_text_tokens=24):
    """Read exact first-frame Qwen tokens with source and shape validation."""
    pooled, text, text_mask, visual = [], [], [], []
    for path in paths:
        source = Path(path)
        record_path = cache_path(root, source)
        if not record_path.is_file():
            raise FileNotFoundError(f'First-frame token cache missing: {record_path}')
        record = json.loads(record_path.read_text(encoding='utf-8'))
        hsi = hsi_path(source)
        if (record.get('source_sha256') != hashlib.sha256(source.read_bytes()).hexdigest() or
                not hsi.is_file() or record.get('source_hsi_sha256') !=
                hashlib.sha256(hsi.read_bytes()).hexdigest()):
            raise ValueError(f'First-frame token cache source changed: {source}')
        token_file = record_path.with_suffix('.tokens.npz')
        if record.get('token_file') != token_file.name or not token_file.is_file():
            raise ValueError(f'First-frame token file missing/mismatched: {record_path}')
        with np.load(token_file, allow_pickle=False) as data:
            v = np.asarray(data['visual'], dtype=np.float32)
            t = np.asarray(data['text_tokens'], dtype=np.float32)
            m = np.asarray(data['text_mask'], dtype=bool)
        p = np.asarray(record['embedding'], dtype=np.float32)
        if (p.shape != (dimension,) or v.shape != (10, dimension) or
                t.shape != (48, dimension) or m.shape != (48,) or
                not m.any() or not all(np.isfinite(a).all() for a in (p, v, t))):
            raise ValueError(f'Invalid first-frame Qwen token cache: {record_path}')
        valid = t[m][:max_text_tokens]
        padded = np.zeros((max_text_tokens, dimension), dtype=np.float32)
        padded[:len(valid)] = valid
        mask = np.zeros(max_text_tokens, dtype=bool)
        mask[:len(valid)] = True
        pooled.append(torch.from_numpy(p))
        text.append(torch.from_numpy(padded))
        text_mask.append(torch.from_numpy(mask))
        visual.append(torch.from_numpy(v))
    return tuple(torch.stack(items).to(device=device) for items in
                 (pooled, text, text_mask, visual))


def load_frame_visual(root, paths, dimension, device):
    """Load source-verified full-frame Qwen vision tokens, without target boxes."""
    rows = []
    for path in paths:
        source = Path(path)
        record_path = cache_path(root, source)
        if not record_path.is_file():
            raise FileNotFoundError(f'Offline Qwen frame cache missing: {record_path}')
        record = json.loads(record_path.read_text(encoding='utf-8'))
        if (record.get('format') != 'qwen25vl_full_frame_visual_2x5_v1' or
                record.get('source_sha256') != hashlib.sha256(source.read_bytes()).hexdigest()):
            raise ValueError(f'Stale offline Qwen frame cache: {record_path}')
        token_path = record_path.with_suffix('.visual.npz')
        if record.get('token_file') != token_path.name or not token_path.is_file():
            raise ValueError(f'Missing offline Qwen visual tokens: {record_path}')
        with np.load(token_path, allow_pickle=False) as saved:
            tokens = np.asarray(saved['visual'], dtype=np.float32)
        if tokens.shape != (10, dimension) or not np.isfinite(tokens).all():
            raise ValueError(f'Invalid offline Qwen visual tokens: {token_path}')
        rows.append(torch.from_numpy(tokens))
    if not rows:
        raise ValueError('Offline Qwen frame batch is empty')
    return torch.stack(rows).to(device=device, dtype=torch.float32)
