# Model boundary and actual source diff

v0.5.3 R2 is an independent copy of the v0.5.2 working source. The executable
diff is limited to `lib/train/data/kpf4_processing.py`,
`lib/train/actors/kpf4.py`, `lib/utils/box_ops.py`,
`lib/test/tracker/dmhst.py`, `lib/test/evaluation/{metrics,runner}.py`,
`lib/train/train_script.py`, `scripts/train_and_watch.py`, and the opt-in
`scripts/dry_sweep_v052_loader.py`, plus new diagnosis scripts. The tracker,
pretrained ViT, spectral/spatial adapters, native Mamba and diffusion decoder
model files are byte-identical to the copied v0.5.2 snapshot.

No new model module, parameter name or tensor shape was introduced. Separate
old-source and new-source model assemblies with their resolved configs and the
same local MAE prior yielded **identical** state-dict key/shape/dtype schemas
(589 tensors) and identical named-parameter shape/trainability schemas (587
tensors). Both have 89,602,522 total and 32,156,890 trainable parameters.
The comparison is saved at
`output/v053_pipeline/diagnostics/model_schema_comparison.json`, with the
two complete source-specific schema files alongside it. The trained target
computation does change:
post-flip geometry validity and per-real-frame masked reductions fix confirmed
bugs. Therefore the v0.5.3 checkpoint is separate, and the old checkpoint
must continue to be loaded with the old source digest. Evaluation changes
only timing accounting and a zero-valid-GT compatibility edge case.

Method-specific semantics, including backbone, Mamba recurrence, diffusion
prediction object, response head and loss weights, retain the original
implementation. The schema comparison proves names, shapes, dtypes and
`requires_grad` flags for these assembled configs; it is not a numerical
prediction-equivalence claim because the supervision fixes intentionally
change training behavior.
