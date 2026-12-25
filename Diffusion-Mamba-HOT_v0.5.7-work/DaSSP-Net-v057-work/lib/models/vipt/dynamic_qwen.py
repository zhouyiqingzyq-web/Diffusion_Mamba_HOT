"""Frozen, causal Qwen observations for the next tracker frame.

The tracker predicts a box first. Qwen then reads the same pseudo-color search
crop and that predicted box; no current-frame annotation enters this path.
The first-frame description stays fixed. This is project-specific integration,
using the local Qwen-DasspNet agent and the first-frame token cache format.
"""

import json
import os
import socket
import subprocess
import sys
import atexit
from functools import lru_cache
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image

from lib.models.vipt.semantic_cache import cache_path


class _QwenInferenceCore:
    def __init__(self, cfg):
        if not cfg.MODEL.SEMANTIC.DYNAMIC_QWEN:
            raise ValueError('Causal Qwen runtime requires DYNAMIC_QWEN')
        qwen_code = Path(cfg.MODEL.SEMANTIC.QWEN_CODE)
        model_path = Path(cfg.MODEL.SEMANTIC.QWEN_MODEL)
        if not qwen_code.is_dir() or not model_path.is_dir():
            raise FileNotFoundError('Qwen code or model directory is missing')
        qwen_device = os.environ.get('DASSP_QWEN_DEVICE',
                                     cfg.MODEL.SEMANTIC.QWEN_DEVICE)
        if qwen_device.startswith('cuda:') and int(qwen_device.split(':')[1]) >= torch.cuda.device_count():
            raise ValueError(f'Qwen device {qwen_device} is not visible; expose a separate GPU')
        sys.path.insert(0, str(qwen_code))
        from qwen_dassptrack.semantic import QwenSemanticAgent, Description, marked_image
        from qwen_dassptrack.prompts import DOMAIN_NOTE
        self.Description = Description
        self.marked_image = marked_image
        self.domain_note = DOMAIN_NOTE
        self.agent = QwenSemanticAgent(str(model_path), qwen_device)
        self.cache_root = cfg.MODEL.SEMANTIC.CACHE_ROOT
        self.mean = np.asarray(cfg.DATA.MEAN[:3], dtype=np.float32)[:, None, None]
        self.std = np.asarray(cfg.DATA.STD[:3], dtype=np.float32)[:, None, None]
        self.calls = 0

    @lru_cache(maxsize=256)
    def _first_description(self, source):
        record_path = cache_path(self.cache_root, source)
        record = json.loads(record_path.read_text(encoding='utf-8'))
        description = record.get('description')
        if not isinstance(description, dict):
            raise ValueError(f'First-frame Qwen description missing: {record_path}')
        domain = Path(record_path).parent.parent.name
        if domain not in self.domain_note:
            raise ValueError(f'Unexpected Qwen sensor domain: {domain}')
        return self.Description(**description), domain

    def _rgb(self, tensor):
        if tensor.ndim != 3 or tensor.shape[0] < 3:
            raise ValueError('Qwen needs a CHW pseudo-color crop')
        values = tensor[:3].detach().float().cpu().numpy()
        return (np.clip(values * self.std + self.mean, 0, 1).transpose(1, 2, 0)
                * 255).round().astype(np.uint8)

    @staticmethod
    def _box(values, width, height, center):
        box = np.asarray(values.detach().float().cpu(), dtype=np.float32)
        if box.shape != (4,) or not np.isfinite(box).all():
            raise ValueError('Non-finite predicted Qwen target box')
        if center:
            cx, cy, w, h = box
            x, y = cx - w / 2, cy - h / 2
        else:
            x, y, w, h = box
        x1 = float(np.clip(x * width, 0, width - 1))
        y1 = float(np.clip(y * height, 0, height - 1))
        x2 = float(np.clip((x + w) * width, x1 + 1, width))
        y2 = float(np.clip((y + h) * height, y1 + 1, height))
        return x1, y1, x2 - x1, y2 - y1

    def _visual_tokens(self, image, box):
        # Same two ROI/context crops and 1+2x2 pooling as the v2 cache script.
        x, y, w, h = box
        cx, cy = x + w / 2, y + h / 2
        rows = []
        source = Image.fromarray(image).convert('RGB')
        with torch.inference_mode():
            for factor in (1.0, 2.0):
                side = max(32.0, factor * max(w, h))
                crop = source.crop((round(cx-side/2), round(cy-side/2),
                                    round(cx+side/2), round(cy+side/2))).resize(
                                        (224, 224), Image.Resampling.BICUBIC)
                inputs = self.agent.processor.image_processor(images=crop, return_tensors='pt')
                vision = self.agent.model.visual
                values = vision(inputs['pixel_values'].to(
                    self.agent.model.device, dtype=next(vision.parameters()).dtype),
                    grid_thw=inputs['image_grid_thw'].to(self.agent.model.device)).float()
                side_tokens = int(values.shape[0] ** 0.5)
                if side_tokens * side_tokens != values.shape[0]:
                    raise ValueError(f'Unexpected Qwen vision token grid: {values.shape}')
                grid = values.T.reshape(1, values.shape[-1], side_tokens, side_tokens)
                pooled = F.adaptive_avg_pool2d(grid, (2, 2)).flatten(2).transpose(1, 2)[0]
                rows.append(torch.cat((values.mean(0, keepdim=True), pooled), dim=0))
        result = torch.cat(rows).cpu().numpy().astype(np.float32)
        if result.shape != (10, 2048) or not np.isfinite(result).all():
            raise ValueError(f'Invalid per-frame Qwen visual tokens: {result.shape}')
        return result

    def _prompt(self, first, domain):
        return (
            'Compare the marked first-frame target with the tentative marked '
            'target in the current pseudo-color SEARCH CROP. The second box is '
            'a tracker prediction and may mark a distractor or empty region. '
            f'Immutable first-frame identity: {first.stable_text()}. '
            f'{self.domain_note[domain]} '
            'Report only confirmed current appearance and visible distractors. '
            'If identity cannot be confirmed, return an empty dynamic_visual list. '
            'Do not infer actual color, material or spectral properties. '
            'Return ONLY JSON with identity (string), stable_visual, dynamic_visual, '
            'distractors and uncertain (arrays of short strings). No coordinates '
            'or reasoning.')

    def observe(self, template, template_boxes, searches, predicted_boxes, sources):
        """Return raw Qwen tokens for the next forward, on the tracker device."""
        if (template.ndim != 4 or searches.ndim != 4 or
                template.shape[0] != searches.shape[0] or
                template.shape[0] != predicted_boxes.shape[0] or
                template.shape[0] != len(sources)):
            raise ValueError('Per-frame Qwen batch mismatch')
        text_rows, mask_rows, visual_rows = [], [], []
        for index, source in enumerate(sources):
            first, domain = self._first_description(str(source))
            first_rgb = self._rgb(template[index])
            current_rgb = self._rgb(searches[index])
            first_box = self._box(template_boxes[index], first_rgb.shape[1],
                                  first_rgb.shape[0], center=False)
            current_box = self._box(predicted_boxes[index], current_rgb.shape[1],
                                    current_rgb.shape[0], center=True)
            try:
                answer = self.agent._generate([
                    self.marked_image(first_rgb, first_box),
                    self.marked_image(current_rgb, current_box)],
                    self._prompt(first, domain))
                proposal = self.Description.parse(answer)
                current_text = '; '.join([
                    *proposal.dynamic_visual, *proposal.distractors,
                    *proposal.uncertain]) or 'Current target appearance unconfirmed.'
            except (ValueError, json.JSONDecodeError) as exc:
                # Schema failure is not a tracking-quality decision. Keep the
                # observed visual tokens and a truthful empty text observation.
                print(f'Qwen update schema fallback: {type(exc).__name__}: {exc}', flush=True)
                current_text = 'Current target appearance unavailable.'
            _, text, mask = self.agent.embed_tokens(current_text, max_tokens=24)
            visual = self._visual_tokens(current_rgb, current_box)
            text_rows.append(text)
            mask_rows.append(mask)
            visual_rows.append(visual)
            self.calls += 1
        target = searches.device
        return (torch.from_numpy(np.stack(text_rows)).to(target),
                torch.from_numpy(np.stack(mask_rows)).to(target),
                torch.from_numpy(np.stack(visual_rows)).to(target))


class CausalQwenPrior:
    """Keep the Qwen model in its own Python environment and visible GPU."""

    def __init__(self, cfg):
        qwen_python = Path(cfg.MODEL.SEMANTIC.QWEN_CODE) / '.venv-qwen/bin/python'
        if not qwen_python.is_file():
            raise FileNotFoundError(f'Qwen Python environment missing: {qwen_python}')
        qwen_device = os.environ.get('DASSP_QWEN_DEVICE',
                                     cfg.MODEL.SEMANTIC.QWEN_DEVICE)
        if qwen_device.startswith('cuda:') and int(
                qwen_device.split(':')[1]) >= torch.cuda.device_count():
            raise ValueError('Per-frame Qwen requires its configured visible GPU')
        settings = {
            'DYNAMIC_QWEN': True,
            'QWEN_CODE': cfg.MODEL.SEMANTIC.QWEN_CODE,
            'QWEN_MODEL': cfg.MODEL.SEMANTIC.QWEN_MODEL,
            'QWEN_DEVICE': qwen_device,
            'CACHE_ROOT': cfg.MODEL.SEMANTIC.CACHE_ROOT,
            'MEAN': list(cfg.DATA.MEAN),
            'STD': list(cfg.DATA.STD),
        }
        parent, child = socket.socketpair()
        parent_fd, child_fd = parent.detach(), child.detach()
        self.process = subprocess.Popen(
            [str(qwen_python), '-u', '-m', 'lib.models.vipt.dynamic_qwen_worker',
             str(child_fd)], pass_fds=(child_fd,), stdout=subprocess.DEVNULL)
        os.close(child_fd)
        self.connection = Connection(parent_fd)
        self.calls = 0
        atexit.register(self.close)
        try:
            self.connection.send(settings)
            reply = self.connection.recv()
            if reply != 'ready':
                raise RuntimeError(f'Qwen worker initialization failed: {reply}')
        except BaseException:
            self.close()
            raise

    def observe(self, template, template_boxes, searches, predicted_boxes, sources):
        if self.process.poll() is not None:
            raise RuntimeError(f'Qwen worker exited with code {self.process.returncode}')
        payload = tuple(value.detach().float().cpu().numpy() for value in
                        (template, template_boxes, searches, predicted_boxes))
        self.connection.send((payload, list(map(str, sources))))
        response = self.connection.recv()
        if not isinstance(response, tuple) or len(response) != 3:
            raise RuntimeError(f'Qwen worker inference failed: {response}')
        self.calls += len(sources)
        return tuple(torch.from_numpy(value).to(searches.device) for value in response)

    def close(self):
        if hasattr(self, 'connection'):
            self.connection.close()
            del self.connection
        if hasattr(self, 'process') and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()


@lru_cache(maxsize=1)
def _shared_runtime(cache_root, model_path, code_path, qwen_device, mean, std):
    """Reuse one Qwen worker across sequential test sequences in one process."""
    from types import SimpleNamespace
    settings = SimpleNamespace(
        MODEL=SimpleNamespace(SEMANTIC=SimpleNamespace(
            DYNAMIC_QWEN=True, CACHE_ROOT=cache_root, QWEN_MODEL=model_path,
            QWEN_CODE=code_path, QWEN_DEVICE=qwen_device)),
        DATA=SimpleNamespace(MEAN=list(mean), STD=list(std)))
    return CausalQwenPrior(settings)


def shared_causal_qwen_prior(cfg):
    semantic = cfg.MODEL.SEMANTIC
    return _shared_runtime(
        semantic.CACHE_ROOT, semantic.QWEN_MODEL, semantic.QWEN_CODE,
        os.environ.get('DASSP_QWEN_DEVICE', semantic.QWEN_DEVICE),
        tuple(cfg.DATA.MEAN), tuple(cfg.DATA.STD))
