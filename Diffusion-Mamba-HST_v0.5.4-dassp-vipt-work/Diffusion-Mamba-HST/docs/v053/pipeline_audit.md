# v0.5.3 pipeline audit (in progress)

## Reproduced baseline before edits

The unmodified v0.5.2 epoch 2 checkpoint was evaluated twice on the physical
HOT2023 validation manifest. Both complete runs contain 87 sequences and
28,330 scored frames. All 87 prediction CSV files agree exactly (maximum
absolute coordinate difference 0). Both report sequence mean AUC
`0.29135121585583806` and DP20 `0.44642731362773985`. The two result files
are `output/dmhst/KPF4_HOT2023_seed0_v052/evaluation/epoch_002/metrics.json`
and `output/dmhst/KPF4_HOT2023_seed0_v052/epoch_002_extra_eval/metrics.json`.
This establishes a reproducibility baseline, not a claim that the tracker is
correct in all cases.

## Confirmed defects

1. **Flip validity (P0).** In v0.5.2 `transform_clip`, a crop center at 0 is
   initially valid, then horizontal flip maps it to 1 (exclusive crop edge),
   while `center_in_crop` and `geom_representable` remain true. A regression
   test failed before the fix and passes after recomputing flags from the
   transformed target in `lib/train/data/kpf4_processing.py`.
2. **Masked nonfinite loss (P0).** v0.5.2 `masked_mean` multiplied a NaN by a
   zero mask, yielding NaN despite no valid contribution. A regression test
   failed before the fix and passes after selecting invalid values to zero
   with `torch.where` in `lib/utils/box_ops.py`.
3. **Microbatch partition changes the objective (P0).** The original KPF4
   response geometry loss reduced over all valid spatial cells in a batch.
   Samples near a crop edge have fewer supported cells, so their relative
   weights changed when the same samples were split across microbatches. A
   deterministic three-sample reproduction measured full-batch loss
   `3.3320903778` versus partitioned weighted loss `3.2955236435` (absolute
   difference `0.0365667343`); see
   `output/v053_pipeline/tests/microbatch_partition_before.log`. The corrected
   actor first computes each real frame's masked focal/box/diffusion means,
   then averages frames. A regression test now checks both loss values and
   response gradients across a 2+1 microbatch partition; it passes.
4. **All-invalid reference-compatible metric (P1).** An all-invalid GT
   sequence produced a NaN `mean_iou` while its AUC/DP20 were zero. The
   golden case failed before the fix at
   `output/v053_pipeline/tests/all_invalid_metric_before.log`. The result
   now reports finite zero `mean_iou` for that explicit corner case while
   preserving the reference-compatible sequence denominator and curves.

The first change affects a boundary training label. The second affects loss
behavior when invalid entries contain nonfinite values. Existing model weights
remain tied to the original v0.5.2 source digest and must be loaded with that
source. These changes do not alter model architecture or state dict shape.

## Geometry evidence

The actual `to_crop`/`from_crop`, actor `response_target`, model
`decode_response`, and a pixel-center ramp pass the golden case
`(193,133,40,20)` with crop `(100,50,320)`, 16×16 index 69, offset
`(0.15,0.15)` and size code `(-0.75,-0.875)`. A separate 5×7 response test
passes. Ten thousand deterministic legal round trips pass the `1e-3` pixel
bound. See `tests/test_v053_pipeline.py`.

## Updated physical and runtime checks, 2026-12-23

Full physical paired decode completed at 61,977/61,977 with zero failures in
`output/v053_pipeline/data_audit/pair_decode_audit.json`. The historical
full-frame identity audit for the same manifest is complete and the decoder
source hash matches. The user-confirmed 71 same-image/different-target pairs
remain in the official split. A second full DataLoader sweep was deliberately
stopped after the user's R2 supplement changed normal startup to on-demand
audits; it is not reported as a new completed sweep.

Native GPU preflight passed for all three domains and for both devices in the
formal run. Epoch 1 completed with 33,329 unique anchors, 0 duplicates,
99,654 real supervised frames, 333 padded positions and 0 recorded
`outside_crop` or `geometry_invalid` flags. This is the first real training
coverage ledger, not an estimate. The epoch 1 checkpoint was atomically
published and an independent validation watcher has launched. See
`validation_report.md` for live gate status and limitations.

`1023` raw scaling remains unchanged. The deterministic 30-frame-per-domain
training-only distributions in `output/v053_pipeline/diagnostics/training_values.json`
do not establish that this divisor is incorrect. Optical registration for all
pairs, fixed-t feature/gradient traces and completed v0.5.3 OPE still require
separate evidence.
