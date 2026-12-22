# KPF3 pinned-source audit

`docs/server_source_evidence.tsv` retains earlier rows and adds twelve v0.4.7 rows with fixed commit, fetched blob SHA, lines, observed mechanism, independent local adaptation and verification path. The public files were read through the GitHub connector at the exact commits in the task prompt; occasional transport failures were retried. No third-party source file or weight was copied into this project. This package itself has no Git metadata, so it has no local commit to report; `runs/v047_source_diff.patch` is the reviewable source comparison against the v0.4.4 work tree.

| Pinned public source | Verified mechanism used as design evidence | License at pinned commit |
| --- | --- | --- |
| CSSTrack `00cccaa`: `hivit.py`, `base_backbone.py`, `csstrack.py` | Stride-4 inner patches and 2×2 merging; distinct z/x positions; band grouping. KPF3 keeps original physical bands and soft groups rather than its 3-channel/hard-group architecture. | Common-name license file not found in checked fixed-commit paths; license status unverified. |
| DaSSP-Net `dd78e70`: `vit_ce_prompt_all.py`, `attn_blocks.py` | Template/search concatenation and progressive prompt; CE restores search token indices. KPF3 uses deep group prompts and a full dense grid, without CE or its ViT weights. | Common-name license file not found in checked fixed-commit paths; license status unverified. |
| HyperTrack `dfec0fb`: `HyperTrack_online.py` | HSI path with joint template/search attention; template caching must respect search dependence. KPF3 caches only independent template stem. | MIT, pinned `LICENSE` blob `0aa985b44c554baf9b94433f11c2b383dbb46ab6`. |
| ODTrack `88c0a8e`: `odtrack.py` | Search-frame track-query propagation. KPF3 retains its independently implemented differentiable visual Cache. | MIT, pinned `LICENSE` blob `d59bbc27cc406570e6fb25b87ec4ad20fdd318d6`. |
| DiffusionTrack `1910ff5`: `diffusiontrack.py` | Explicit encoder/decoder phases; published file handles boxes. KPF3 denoises its existing local response field. | MIT, pinned `LICENSE` blob `d59bbc27cc406570e6fb25b87ec4ad20fdd318d6`. |
| Mamba `e9594ce`: `mamba_simple.py` | Causal convolution cache and input-dependent selective step. KPF3 temporal PyTorch step is independent; spatial mixer invokes installed native Mamba. | Apache-2.0, pinned `LICENSE` blob `f4abe24eb520fbb077753ae4f34bfaa43cb3b83f`. |
| ZigMa `37d837b`: `model_zigma.py` | Diffusion block normalization and conditioning/scan arrangement. KPF3 uses separate visual/time affine and its own spatial scan. | Apache-2.0, pinned `LICENSE.txt` blob `4947287f7b5ccb5d1e8b7b2d3aa5d89f322c160d`. |
| DiM `292b228`: `normalization.py` | Adaptive normalization conditioned on auxiliary input; local implementation uses independent visual/timestep projections. | License not verified at pinned commit. |
| Diff-Mamba `f0da2e3`: `model.py` | Gated depthwise FFN; KPF3 uses the existing locally written `LocalGatedFFN`. | License not verified at pinned commit. |
| HoTMoE `ed43b0d`, HyMamba and DeTrack | HoTMoE was prior background evidence for grouping; no MoE is added. HyMamba and DeTrack remain paper-only because their pinned implementation was not reviewed for this design. | Not applicable to copied code; none copied. |

Source mechanisms do not establish HOT2023 metric equivalence or tracking improvement. The local OPE uses a declared strict-IoU sequence-mean metric and separately named OSTrack-compatible variant; an exact official HOT2023 scorer match has not been independently proven.
