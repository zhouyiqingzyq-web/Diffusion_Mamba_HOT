# KPF4 data and causal protocol (v0.4.9)

## Evidence and scope

The official HOT2023 manifest is `Diffusion-Mamba-HST_v0.4.7-work/Diffusion-Mamba-HST/runs/hot2023_manifest_v047.json`, SHA-256 `cb2ae6d7eebb394367ed2d0181afa5866368376ca7116d0f0b4fe1ae055dd436`. The earlier full raw/decoded audit at `/tmp/dmhst_kpf3_v047_zhouyiqing_20261221/audit.log` covered all 61,977 frames: zero unresolved cross-split collisions, zero GT-center coordinate warnings, and 71 confirmed shared-frame pairs. The user confirmed those 71 frames belong to separate target tracks and confirmed the 11 same-name VIS groups in separate splits are independent recordings. These are explicit manifest exceptions, not inferred from names.

| Split | Sequences | Frames | VIS | NIR | RedNIR |
| --- | ---: | ---: | ---: | ---: | ---: |
| training | 109 | 33,547 | 54 | 40 | 15 |
| validation | 87 | 28,430 | 46 | 30 | 11 |

The table counts sequences by domain. The training anchor enumeration produces 33,329 anchors: VIS 18,819, NIR 8,136, RedNIR 6,374. Each eligible valid annotated frame after the sequence's first valid frame appears once as an anchor. The full epoch DataLoader shuffles without replacement. No validation sequence enters the loader or optimizer.

The manifest-wide sequence and GT-row summary is now saved at `/tmp/dmhst_kpf4_v049_zhouyiqing_20261222/data_audit/sequence_summary.csv`: training has 33,438 valid and 109 invalid GT rows; validation has 28,417 valid and 13 invalid GT rows. Three one-sequence, one-band diagnostic figures (`RedNIR_example.png`, `VIS_example.png`, `NIR_example.png`) show original template/search frames, GT, jitter crop, and the corresponding training crops. The displayed band is ordinal 0 with unknown wavelength. The figures are representative samples; the full raw and decoded audit remains in the run's `audit.log`.

## Actual call path

`tracking.train` → `lib.train.train_script.run` → `build_train_dataset` → `KPF4ClipDataset` → `anchors/sample_indices` → `KPF4Processing` → `TrackerTrainer` → `KPF4Actor` → `Tracker.context/denoise` → checkpoint. `scripts.watch_epochs` independently invokes `tracking.test` → `lib.test.evaluation.runner` → `load_tracker/track_sequence` → saved float predictions and metrics.

`sample_indices` takes 1–3 ordered, valid searches ending at the enumerated anchor. It chooses only earlier valid searches inside a 12-frame window, without replacement. It chooses an earlier valid template before the first selected search. A short sequence contributes one or two searches and right-side `temporal_valid=False` padding. Crop and transform random streams are keyed by epoch seed, anchor index and purpose. No future image or validation GT is supplied to training or tracking state.

HOT2023 frames decode as native 15/16/25-band cubes padded to 32, with a real-band mask. The manifest has physical band order but no measured wavelength values, so metadata marks the ordinal as unknown wavelength. Crop uses a continuous origin and ceil-quantized side. Training search crop is centered on a jittered current GT box; the target is `cx,cy,w,h` normalized to that crop. The same flip and spectral gain apply across each clip. Test search crop is centered on the previous prediction and does not use current GT. The model sees `z,x,zm,xm,zw,xw` plus causal visual state; targets and audit sidecars stay in the Actor.

The template determines four soft spectral slot assignments. Search availability renormalizes each slot but search pixels do not change its identity. A missing template band uses a learned missing descriptor and known band metadata, never a fabricated template measurement. The Actor advances visual state once for each real search, weights clip loss by real search count, and omits padded frames from supervision.

## Verification and outstanding work

The local KPF4 tests cover all-anchor enumeration, short clips, crop roundtrip, fixed slots, outside-crop supervision and a masked clip backward pass. Real HOT2023 batch-4 native CUDA preflight passed with 6,401 MiB peak allocated; separate GPU batch-1 preflight passed with 1,064 MiB. Both are diagnostic batches, not validation scores. The v049 formal supervisor completed its own full raw/decoded audit and is training epoch 1; full-epoch coverage and independent OPE remain pending. Current evaluation retains the historical project OPE protocol; an independently verified official HOT2023 scorer is unavailable.
