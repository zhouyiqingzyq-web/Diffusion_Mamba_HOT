# v0.2.0 validation report — CPU synthetic checks only

Status: verified execution, **not** validated HOT benchmark performance.

- Runtime: Python 3.12.16, torch 2.7.1+cpu; no GPU/native Mamba available. Mamba uses independent PyTorch reference backend.
- 19 unittest methods passed, including looped subtests: legacy A/B/C/D/S/E variants and enhanced 21 H/HB/J variants, chronological clip and shared template, masked 15/16/25 mixed-band invariance (including invalid NaN sentinel), sparse expert dispatch and router gradients, negative/center-offset target roundtrip, temporal BPTT and NFE-invariant next state, future-annotation independence, mock local ViT strict load and frozen layer/projector gradients/reload.
- CLI matrix: H0/H1/H2/H3, 1 synthetic epoch each, seed 0, 6 training clips per run and 2 development sequences. 8 eval/profile pairs: H0/H1 one direct pass each, H2/H3 NFE=1,2,4. Summarization completed with H-family factorial interaction. No test-split metrics were used.
- CLI selected J: H3_no_time, H3_moe, H3_legacy each trained one synthetic epoch, then DEV online inference and profile at NFE 2. All 3 completed.
- Independent profile diagnostic H3 NFE=4, 5 repeats: 5 context calls and 20 denoise calls; confirms context once and denoise four times per frame. Partial operator FLOPs are incomplete.
- All recorded metrics are explicitly synthetic. Do not cite numeric AUC/DP20/FPS from this folder as model quality or HOT benchmark evidence.
- Not run: actual HOT decoding manifest (no data), native Mamba training or GPU speed/memory, real pretrained ViT weight loading and generalization, full multi-seed J/HB training, official HOT evaluator cross-calibration. These are server tasks.
