# v0.4.4 training source audit (2026-12-21)

The v0.4.1 source used for the live v0.4.2 run remains untouched. This work is an isolated copy at `Diffusion-Mamba-HST_v0.4.4-work/Diffusion-Mamba-HST`. Neither project directory has Git metadata; a `git diff --no-index` artifact is used. Historical results and the v0.4.2 processes are retained.

## Source boundary

The local public CSSTrack HOT2020 copy at `/data/zhouyiqing/tmp/CSSTrack/CSSTrack-HOT2020` has actual Python files but no `.git`, so its fixed commit cannot be independently verified here. The previously audited public commit is `00cccaa336183fc4a909e106b3000d5954d9e017`; this round's observations refer to local files, with Git blob hashes in `server_source_evidence.tsv`. No third-party code was copied.

| Local public file and lines | Observed responsibility | Independent adaptation |
| --- | --- | --- |
| `lib/train/run_training.py:16-104` | CLI, seed and dispatch to train script | Thin `lib/train/run_training.py`; preserves every existing tracking.train flag |
| `lib/train/train_script.py:112-180` | Builds loader, model, actor, optimizer and trainer | Single `lib/train/train_script.py` assembly; no validation loader or implicit pretraining |
| `lib/train/base_functions.py:35-143` | Builds data loaders and optimizer; HOT2020 loader drops tail batches and makes val loader | Training-only factory with `drop_last=False`, original single AdamW |
| `lib/train/data/processing.py:69-154` | Separate current-GT jitter, crop, box and attention mask construction | `HSITrackingProcessing`; shared floating-point HSI geometry stays in `lib/data/processing.py`; no RGB transform or extra model mask |
| `lib/train/data/sampler.py:42-177` | Visible causal frame choices and processing callback; fixed sample count and replacement | Explicit eligible `(sequence,last_search)` index and distinct chronological search frames, without replacement across epoch |
| `lib/train/trainers/base_trainer.py:9-170` | Epoch loop, checkpoint lifecycle and periodic save | Separate base and tracker trainers; every official epoch published immutably after load verification |

The original local `lib/train/trainers/trainer.py` combined configuration, manifest checks, data loading, model and optimizer creation, gradient accumulation, statistics and checkpoint publication. `lib/train/data/dataset.py` combined index enumeration, selection, decoding, crop and augmentation. The final roles and actual calls are in [TRAIN_FRAMEWORK_CALLGRAPH.md](TRAIN_FRAMEWORK_CALLGRAPH.md).

The model, diffusion target, loss weights, network dimensions, optimizer hyperparameters and online tracker code were not changed. `DMHSTActor` now rejects unexpected clip keys before time slicing; the existing ten tensor fields are unchanged. The new crop strategy is a separate data semantic change, enabled only by explicit `data.search_crop_mode: gt_jitter`. Config merge order remains base → enhanced/next/KP common → user YAML → variant → CLI. Old checkpoints lacking this field continue to select `past_gt`.

Outstanding optional work: spatial padding mask is not fed to the model; variable length clips are not implemented because all 109 real training sequences already have eligible three-search clips. The sampler still uses the original index eligibility and per-epoch shuffle. A read-only epoch-1 selected-frame audit is in `runs/v044_audit/data_index_coverage_epoch1.json`; automatic per-epoch coverage artifacts are not yet emitted by the live trainer. Eligible anchor count is checked by the existing protocol and trainer.
