"""IMEC25 annotated training sequences, matching the IMEC25 test decoder."""

import os
import numpy as np

from .hsi3d import HSI3D


class IMEC25Train(HSI3D):
    def __init__(self, root, image_loader=None):
        super().__init__(root=root, image_loader=image_loader, split='NIR')

    def get_name(self):
        return 'imec25_train'

    def getAllImageInfo(self):
        info = {}
        trailing = {}
        for name in self.sequence_list:
            seq = os.path.join(self.root, name)
            hsi_dir = os.path.join(seq, 'imgs')
            rgb_dir = os.path.join(seq, 'HSI-FalseColor')
            hsi = sorted(item for item in os.listdir(hsi_dir) if item.endswith('.tif'))
            rgb = sorted(item for item in os.listdir(rgb_dir) if item.endswith('.jpg'))
            if not hsi or [os.path.splitext(x)[0] for x in hsi] != [
                    os.path.splitext(x)[0] for x in rgb]:
                raise ValueError(f'Misaligned IMEC25 HSI/false-color frames: {name}')
            if [os.path.splitext(x)[0] for x in hsi] != [
                    f'{index:04d}' for index in range(1, len(hsi) + 1)]:
                raise ValueError(f'IMEC25 frame IDs are not a contiguous prefix: {name}')
            gt = []
            with open(os.path.join(seq, 'groundtruth_rect.txt')) as stream:
                for line in stream:
                    values = np.fromstring(line.strip().replace('\t', ','), sep=',')
                    if values.shape != (4,) or not np.isfinite(values).all():
                        raise ValueError(f'Invalid IMEC25 ground truth in {name}: {line!r}')
                    # The 5x5 mosaic annotation is in mosaic pixels. Match
                    # tracking/test_hsi_mgpus_all.py's floor(raw_gt / 5).
                    gt.append(np.floor(values / 5).astype(np.float32))
            if len(gt) < 5 or len(gt) > len(hsi):
                raise ValueError(f'Invalid IMEC25 annotation length: {name}: '
                                 f'{len(gt)} labels, {len(hsi)} images')
            if len(gt) < len(hsi):
                trailing[name] = len(hsi) - len(gt)
            count = len(gt)
            info[name] = {'hsi_dir': hsi_dir, 'hsi_fc_dir': rgb_dir,
                          'anno-hsi': gt, 'hsi': hsi[:count], 'hsi_fc': rgb[:count]}
        print(f'IMEC25 train: {len(info)} sequences, '
              f'{sum(len(item["anno-hsi"]) for item in info.values())} annotated frames; '
              f'unlabelled trailing images excluded: {trailing}', flush=True)
        return info
