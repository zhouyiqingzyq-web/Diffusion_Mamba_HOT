# Codex session record (visible through 2026-12-25)

## Project
- Repository: https://github.com/zhouyiqingzyq-web/Diffusion_Mamba_HOT
- Local project: `/data/zhouyiqing/tmp/Diffusion_Mamba_HOT`
- Latest local code: `DaSSP-Net-v057-work/`

## Work completed
- Fixed focal loss numerical stability by clamping predictions to `[1e-6, 1 - 1e-6]`.
- Added finite-loss checks in the trainer.
- Adjusted HOT2023 training configuration to batch size 8 and ran on GPU 1.
- Evaluated the epoch 1 checkpoint on HOT2023 validation using GPU 2.
- Started parallel evaluation of all epoch checkpoints with five workers.
- Recorded evaluation metrics and launch/output logs under `output/dmhst/`.

## Evaluation snapshot
- Epoch 1: VIS 0.6090, NIR 0.6813, RedNIR 0.5639.
- Best three-domain average observed around epoch 4: 0.6324.
- Per-epoch metric JSON files are included in the v0.5.7 artifact directory.

## Publishing
- Previous repository history was preserved.
- The v0.5.7 source, configs, scripts, selected logs, metrics, and evaluation launcher were committed under:
  `Diffusion-Mamba-HOT_v0.5.7-work/`
- This file records the Codex-visible session state requested by the user.
