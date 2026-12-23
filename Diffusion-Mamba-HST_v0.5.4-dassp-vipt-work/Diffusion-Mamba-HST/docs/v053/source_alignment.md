# v0.5.3 source alignment (in progress)

The v0.5.2 working directory has no Git metadata. The last uploaded source
snapshot was `8faedebf85dd9ffbac8e552669d4f472497e51f2`; it is an identity
reference, not proof that the live directory has that Git commit. v0.5.3 work
is an isolated copy; the live v0.5.2 process and checkpoint sources are intact.

## Source actually read

| Project and identity | Real source | Observed behavior | Current KPF4 comparison |
| --- | --- | --- | --- |
| SSTtrack local archive; commit not verifiable from local `.git` | `lib/train/data/processing_utils.py:12-100` | `sample_target` rounds crop origin to integers, pads and resizes; `transform_image_to_crop` uses its own `(crop_sz-1)/2` convention | KPF4 `lib/data/processing.py:14-26,54-60` uses a continuous origin and `grid_sample(align_corners=False)`. The two formulas must not be mixed. Golden and 10,000 round trips test the KPF4 contract. |
| CSSTrack local archive; commit not verifiable from local `.git` | `CSSTrack-HOT2020/lib/test/tracker/csstrack.py:134-151` | Maps a predicted crop box back using previous predicted center and resize factor | KPF4 `lib/test/tracker/dmhst.py:103-119` uses the exact saved crop `spec` for inverse mapping; this is equivalent in intent and different in rounding. |
| CSSTrack local archive; commit not verifiable from local `.git` | `CSSTrack-HOT2020/lib/train/dataset/hsi3d.py:115-187` | Extracts 4×4 mosaic bands, with RedNIR treatment in its own pipeline | KPF4 `lib/data/hsi_reader.py` decodes the declared native band order and returns 15/16/25 channels without KPF4 spectral padding. |
| DaSSP-Net `dd78e70e9abd1b3f340d442819927bef8a26c593` (local Git HEAD verified) | `lib/train/dataset/hsi3d.py:104-195` | Uses 5×5 NIR, 4×4 VIS/RedNIR and 15 RedNIR bands; concatenates false color and HSI | KPF4 keeps the two modalities separate for its own existing conditioner. Band counts agree; normalization and network interface differ by method and are not copied. |
| HyperTrack local archive; commit not verifiable from local `.git` | `lib/train/dataset/hsi3d.py:150-198`; `lib/train/base_functions.py:27-48` | Converts 4×4 VIS/RedNIR and 5×5 NIR mosaics to 16/15/25 channels, then loads requested frame IDs; registers each domain as a dataset | KPF4 retains native sensor decoding and lazy requested-frame access, and uses a homogeneous domain batch rather than a pooled sampled dataset. HyperTrack's uint8 cube conversion is not copied. |
| CSSTrack local archive; commit not verifiable from local `.git` | `lib/train/base_functions.py:35-105`; `lib/train/data/sampler.py:23-62` | Dataset → sampler → processing → loader with a fixed samples-per-epoch and `drop_last=True` | KPF4 uses the same staged access pattern but an immutable eligible-anchor set, no replacement and no dropped domain tails. The official full-training requirement takes precedence over the reference sampling count. |

These local reference snapshots establish code behavior. Their cited upstream
commit identities remain unverified except DaSSP-Net; the HyperTrack local
archive is `/data/zhouyiqing/tmp/HyperTrack/HyperTrack-main`, and `git
rev-parse HEAD` there returned "not a git repository". The previously cited
HyperTrack hash is therefore **not** asserted as a verified identity here.
No reference result has
been presented as a v0.5.3 experiment.

## Local licensing check

The HyperTrack archive contains a top-level `LICENSE` with MIT text and
copyright 2021 Multimedia Research. No top-level LICENSE/COPYING/NOTICE file
was found within two levels of the local CSSTrack, SSTtrack or DaSSP-Net
snapshot roots. This is a local-file observation, not a conclusion about
upstream licensing. The v0.5.3 changes use those implementations as
comparison evidence; no source file from a reference project was copied into
the v0.5.3 tree.
