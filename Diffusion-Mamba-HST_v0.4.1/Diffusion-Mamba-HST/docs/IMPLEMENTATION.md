# 实现、变量定义与真实研究边界

## 模型张量

统一输入 z: B×Cmax×128×128、x: B×Cmax×256×256，band mask B×Cmax，wavelength descriptor B×Cmax×2（nm/1000+known flag），历史已观测框 B×T×4。每波段共享 Conv2D patch 投影，位置与波长 embedding、masked weighted pooling 得到 native-band token。共同模板—搜索 cross attention 得到 F: B×N×D，N=256（默认 16×16 token grid）。每帧条件只编码一次；模板像素缓存但模板编码暂未跨帧缓存。所有扩散步重用 F。

A0/A1: same denoiser inputs with all-zero state and t=0, no stochastic forward; A2/A3: random training step of cosine variance-preserving schedule, x0 MSE + same localization losses; DDIM eta=0 with nfe explicitly chosen. Time embedding enters per-block scale/shift. Each block uses a common FFN and either global attention or unidirectional/bidirectional Mamba. Native Mamba calls are independent per denoising step, not cross-diffusion state caches. D temporal branch recomputes an observed-history sequence; not persistent per-video hidden cache.

| Object | State at default dimensions | Target definition / decoding |
|---|---|---|
| response | B×256×5 | Gaussian center response mapped [-1,1], normalized cx,cy,w,h fields; argmax heat then select corresponding box field |
| box | B×8×4 | repeated normalized clean boxes, random noisy candidates; local feature grid sampled at noisy centers plus pooled F and learned candidate embeddings; maximum learned IoU score, no oracle |
| latent | B×8×16 | trained frozen BoxCodec of normalized target box; decodes recovered latent to bbox; no image identity/appearance supervision |
| residual | B×256×5 | r=(Y-base.detach())/2 in [-1,1], base itself supervised; final base+2r clipped. Base + refiner joint training; base condition shared; compare deterministic residual same architecture |
| trajectory | B×(T+1)×4 | observed history (simulated from past jittered GT in train, actual predicted boxes at inference) plus current target; padding excluded from SSM; clean current output used. No future annotation, no retrospective correction |
| prior | B×256×5 | direct localization branch + noisy training branch sharing denoiser/encoder; inference only direct branch, decoder calls=1/NFE=0. Not separately pretrained diffusion or distillation |

Only normalized crop coordinate state is diffused; encoder context is clean. For absent/out-of-crop target, dense heatmap is zero; box loss is masked, not forcibly re-centered. Dense sizes above crop size are excluded as invalid for normalized representation. No target identity confidence gate/anchor reference template update/heuristic peak threshold. Candidate sampling uses a learned score, not ground truth.

## Additional ablations
C modes: simple local add, channel concat projection, global FiLM, cross-attention, visual prefix token (time still adapts each block). C modes add parameters; compare at same base width and also matched budget.
D: spatial SSM in decoder (off keeps FFN and condition encoder), spectral SSM on pooled per-band tokens sorted by physical wavelength when known, temporal causal SSM on observed bbox sequence. D0-D7 are axis-specific controllable prototypes, not dense all-band/all-frame cuboid scans. All-valid masks fast path; invalid padding gathered out before SSM. No future-frame access.
S: raster vs serpentine on dense state order and aligned spatial conditions, undo permutation before readout; forward/backward parameter count changes. E: VP x0/epsilon/v conversion to clean state; linear Flow Matching with velocity target, explicit Euler, same NFE grid. Different losses/scales may require independent dev-only tuning with equal budget. E variants tested for CPU forward/backward/sample, not formally trained on HOT.

## Fair research
- Do not treat A3>A0 alone as synergy. Compare A3-A1 against A2-A0 at each NFE. A0/A2 and A1/A3 are exactly the same architecture apart from training and input steps. A0 vs A1 use equal token width/depth but not necessarily equal trainable params; profile and separately adjust decoder-only capacity for resource-matched study. Beware encoder/branch/aux loss differences in B/C/D.
- Same manifest, same seed list, optimizer, epoch, sampling, preprocessing, crop factors, metric semantics. No test-driven hyperparameter selection, no test data pretraining.
- Direct controls always run one decoder call (NFE=0). Match deterministic multi-iteration/extra-depth compute as an additional needed control if concluding probabilistic sampling is essential; v0.1 does not include a dedicated repeated deterministic refiner or DeTrack-style untied in-layer schedule.
- Low-dimensional candidate Mamba ordering is artificial learned slot order and may give no benefit. Residual route may fail when base drifts. Current trajectory route only encodes coordinates, does not use full historical HSI token caches. B6 shared auxiliary denoising is not pretraining or teacher/student distillation. These are explicit limitations.
- AUC defined arithmetic average of 21 success thresholds using IoU > threshold (perfect trajectory AUC 20/21 under this discrete convention). DP20 uses <=20 reconstructed-image pixels. Sequence averaging primary, frame mean also reported. No fabricated official score. Verify against official HOT scripts including first-frame, absence and coordinate conventions; adapt all groups consistently.
- Actual NFE = number of denoiser calls. Direct has 0 diffusion NFE and 1 decoder call. Euler fixed-step Flow Matching uses nfe calls, no CFG. ODE adaptive, learned variance, DPM-Solver, separate policy of self-conditioning, teacher/student distillation, full online recurrent memory and optimized sparse proposal selection are not implemented in this version.
- GPU synchronization, warmup, per-frame I/O/crop/transfer/model post-processing timing. Template init excluded. Peak allocated GPU memory excludes other processes, not total device memory. torch profiler FLOPs counts supported ops only; custom fused Mamba FLOPs not complete. Do not equate a ref scan CPU run to native CUDA performance.

## Research inspiration (not copied source)
- DiS: https://arxiv.org/abs/2402.05608 ; https://github.com/feizc/DiS (time token, state-space denoising).
- ZigMa: https://arxiv.org/abs/2403.13802 ; https://github.com/CompVis/zigma (scan, flow matching/time modulation).
- DiM: https://arxiv.org/abs/2405.14224 ; https://github.com/tyshiwo1/DiM-DiffusionMamba (spatial state-space).
- DiMSUM: https://arxiv.org/abs/2411.04168 ; https://github.com/VinAIResearch/DiMSUM (complementary domains, not wavelength wavelets).
- MANTA: https://arxiv.org/abs/2501.08837 ; https://github.com/olga-zats/DIFF_MANTA (sequence x0, conditional SSM).
- DiffusionTrack: https://github.com/VISION-SJTU/DiffusionTrack (candidate coordinate diffusion).
- DeTrack: https://arxiv.org/abs/2501.02467 (in-model denoising comparison; not implemented as exact replication).
- TOTP: https://openaccess.thecvf.com/content/ICCV2025/papers/Ren_TOTP_Transferable_Online_Pedestrian_Trajectory_Prediction_with_Temporal-Adaptive_Mamba_Latent_ICCV_2025_paper.pdf (latent motion; current simplified localization codec/trajectory).
- RDIT: https://arxiv.org/abs/2509.02341 (residual diffusion inspiration).
- Diff-Mamba: https://doi.org/10.1016/j.neucom.2025.131930 ; https://github.com/shike801/Diff-Mamba (training diffusion features, not native Mamba denoising).

This project is an independently authored controlled experimental implementation, not a reproduced paper benchmark. No external project code is copied.
