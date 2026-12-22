# KPF3 architecture and data flow

KPF3 is the sole new formal model in this work directory. It starts from random weights and retains the KP3 five-channel local response target, cosine DDIM objective, causal group visual state, and independent OPE evaluation. The older KP3 and legacy modules remain loadable. The complete official recipe is `experiments/dmhst/hot2023/kpf3.yaml`; `experiments/debug/kpf3_smoke.yaml` is synthetic-only.

| Stage | Formal shape for batch B | Implementation |
| --- | --- | --- |
| Native input | Z: B×32×128×128, X: B×32×256×256; 15/16/25 valid physical bands before augmentation | `lib/train/data/processing.py`, `lib/data/reader.py` |
| Shared hierarchical band stem | Z: B×32×64×128, X: B×32×256×128; invalid bands zeroed before projection | `backbones/hierarchical.py`: stride-4 1→32, two MLPs, 2×2 merge→64, two MLPs, 2×2 merge→128 |
| Soft spectral groups | Z native 64×128; X native 256×128; Xg B×4×256×128 | Existing `PairSpectralGroups`; all-band residual retained, no hard band selection |
| Joint encoder | Z B×64×128, X B×256×128 | Four pre-norm self-attention/FFN blocks over 320 tokens, with per-layer group prompts and independent template/search position/type encodings |
| Causal group SSM | F B×256×128; current tokens B×4×128; Cache conv B×4×128×2, SSM B×4×128×8 FP32, tokens B×4×128 | Existing functional `StreamingVisualSSM`; one update per observed search frame |
| Static frame memory | M B×84×128 | 64 joint template tokens + four 2×2 pooled search group maps (16) + four current SSM tokens |
| Diffusion decoder | x_k B×256×5 → x0_hat B×256×5 | Four layers, each cross-attention to M, alternating row/column bidirectional native spatial Mamba, LocalGatedFFN; F and timestep enter every layer |
| Readout | One cxcywh box per frame | Maximum response and local offset/size, mapped from search crop to image |

The frame context caches per-layer visual affine and projected memory K/V only during that frame's denoising calls. Training retains the graph. Template cache holds only independent pre-interaction stem output; joint template tokens depend on the current search and are recomputed. Each DDIM step reads the same updated frame state and never advances video time.

Training uses one earlier template and three distinct, increasing search frames from the same training sequence, with GT-jittered search crops for data construction and supervision. The current GT is absent from the conditioner and decoder inputs. Inference crops from the previous prediction. KPF3 confines its image-space output box to the decoded image dimensions before using it for the next crop; this geometric bound prevents unbounded crop growth and uses no confidence or GT signal. Historical model inference is unchanged.

All new parameters are trained jointly. The native CUDA model has 3,583,123 trainable parameters. There is no RGB prior, external pretrained weight, MoE, candidate elimination, extra box head, or validation-driven setting change. The temporal selective step is the project's differentiable PyTorch implementation; the spatial mixer uses `mamba_ssm.Mamba` native CUDA.

The fixed-commit public-source observations and local adaptation map are appended to `docs/server_source_evidence.tsv`. They support mechanism choices and do not imply exact replication or performance improvement. Apache-2.0 text was verified at the pinned Mamba and ZigMa commits; a common-name license file was not obtained for the checked CSSTrack and DaSSP-Net commits. No external source file or weight is bundled into KPF3.
