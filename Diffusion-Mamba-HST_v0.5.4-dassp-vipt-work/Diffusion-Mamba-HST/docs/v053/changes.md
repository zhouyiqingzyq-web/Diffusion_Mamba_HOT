# v0.5.3 change record

The working tree was copied from the intact v0.5.2 source into
`Diffusion-Mamba-HST_v0.5.3-work/Diffusion-Mamba-HST`.

| File | Change | Evidence |
| --- | --- | --- |
| `lib/train/data/kpf4_processing.py` | Recompute center and geometry validity after a horizontal flip. | A center at 0 maps to the exclusive edge at 1. The regression test failed before this edit and passes after it. |
| `lib/utils/box_ops.py` | Use `torch.where` for masked mean selection. | `NaN * 0` returned NaN on the original source; the regression test now yields finite value and zero invalid gradient. |
| `tests/test_v053_pipeline.py` | Add flip, masked loss, golden response/readout, non-square grid, pixel ramp, 10,000 geometry round trips, and a four-step diffusion oracle. | Seven tests pass. |
| `tests/test_v053_metrics.py` | Add five golden OPE cases for the existing primary and reference-compatible metrics. | Five targeted tests pass; no evaluator behavior changed. |
| `scripts/audit_v053_crops.py` | Record real three-domain paired HSI/FC crop overlays and GT coordinate round trips. | Executed on one training frame per domain; report and PNGs in `output/v053_pipeline/diagnostics/crops`. |
| `scripts/audit_v053_optimizer.py` | Report actual prior loading, model freeze state and optimizer group membership. | Executed under host permissions; report in `output/v053_pipeline/diagnostics/optimizer_audit.json`. |
| `scripts/audit_v053_values.py` | Report native-value and target/background distributions using deterministic training-only frames. | Executed on 30 valid frames per domain; report in `output/v053_pipeline/diagnostics/training_values.json`. |
| `lib/test/tracker/dmhst.py`, `lib/test/evaluation/runner.py` | Separate paired raw/FC decode time from tracker compute and report their sum as end-to-end tracked-frame time. | Original `decode_paired` call preceded `track_paired`'s timer; the prior `end_to_end` label omitted decode. A timing-contract test and the 86-test full suite pass. Metric formulas and predictions are unchanged. |
| `lib/train/actors/kpf4.py`, `lib/utils/box_ops.py` | Define KPF4 location and diffusion reductions per real frame before averaging, making valid-frame-weighted gradient accumulation invariant to microbatch partition when support sizes differ. | A three-sample full/2+1 batch regression failed before the fix by 0.03657 loss, then passed for value and gradient. The 86-test full suite passes. This changes training behavior, so new weights are in a separate run. |
| `scripts/dry_sweep_v052_loader.py` | Fail on an all-padding real crop and report padded pixel fraction and invalid geometry counts. | Independent on-demand tool. Repeated full dry sweep was stopped under the user's R2 supplemental instruction; same-manifest historical complete report was reused. |
| `lib/test/evaluation/metrics.py` | Return finite zero mean IoU for an all-invalid reference-compatible sequence. | Golden case first failed with NaN; after the fix seven targeted metric tests pass. No valid-frame metric values change. |
| `experiments/dmhst/hot2023/kpf4_v053.yaml` | New run identity with the same numerical overrides as v0.5.2. | No batch, accumulation, sampling, epoch, NFE or warmup change. |
| `lib/train/train_script.py`, `scripts/train_and_watch.py` | Make paired audit optional at normal startup; validate and reuse a completed matching report when provided. | Live `audit_reuse.json` names the historical report and matching manifest. Startup completed without a new full decode or full loader scan. |
| `docs/v053/*` | Record source comparisons, audit status, validation evidence and run instructions. | Source paths and outputs cited in each document. |

No Backbone, Mamba, Diffusion Decoder, loss weight, tensor interface, or
checkpoint state dict shape has been changed. Because training labels and
masked reductions can change, the formal v0.5.3 run started from the verified
original pretrained weight in an isolated directory. Its epoch 1 checkpoint
and independent watcher are live. Existing v0.5.2 results remain separate.
