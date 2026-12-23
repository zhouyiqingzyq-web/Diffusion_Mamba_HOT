# Frozen v0.5.3 R2 training recipe

The formal run uses `experiments/dmhst/hot2023/kpf4_v053.yaml`; its full merged
configuration is in `output/dmhst/KPF4_HOT2023_seed0_v053_R2/resolved_config.yaml`.
The numerical training recipe is the v0.5.2 recipe: native Mamba, HOT2023
training all legal anchors, domain-homogeneous batch 8, gradient accumulation
2, 1–3 real causal search frames and masked time padding, 30 epochs, seed 0,
AdamW new-group LR `1e-4`, ViT last-four LR `1e-5`, weight decay `1e-4`,
three-epoch optimizer-step linear warmup followed by cosine, gradient clip 1,
and NFE 4 evaluation. Validation is an OPE set, not a tuning source.

`output/v053_pipeline/diagnostics/optimizer_audit.json` checks 32,156,890
trainable parameters, one membership each, and 150/150 mapped MAE tensors.
Native CUDA batch-8 VIS/NIR/RedNIR forward, backward and update checks are
recorded under `output/v053_pipeline/gpu_preflight/`. The live run's own GPU 1
and GPU 0 preflights are in its `preflight_*.json` files. Epoch 1 completed
4,167 microbatches and 2,084 optimizer steps with no AMP skip. Mean measured
gradient norm *before* clip was 54.1505; clip 1 was applied by the trainer.
This norm is not evidence that a different clip threshold improves OPE.
The first recorded microbatch had no completed optimizer update and logged
new/ViT group LR `1.599488e-8`/`1.599488e-9`. After 25 actual updates
(microbatch 50), rates were `4.158669e-7`/`4.158669e-8`; after 250 updates
(microbatch 500), `4.014715e-6`/`4.014715e-7`. These values come from
`checkpoints/train_steps.jsonl`, rather than an inferred scheduler example.

The original step schedule is retained because the warmup and clip values
have not been shown to be wrong. Reference projects have different temporal
sampling and loss scales; their literal scheduler, clip or fixed
`samples_per_epoch` values are not a valid transfer. First-step parameter
update norms and controlled training-only short-fit evidence remain
unmeasured. No validation-based hyperparameter choice was made.
