# KPF4 data and causal protocol (v0.5.2)

## Evidence and scope

The v052 official paired manifest is `runs/hot2023_manifest_v052.json`, SHA-256 `0a82ec60503eadf18a4fca89afe75fd28207f8c0088ded923b6ed555b37c7c30`. Its separate raw/official FalseColor audit decoded all 61,977 frames with zero errors. The identity ledger found 71 confirmed cross-split shared-pixel pairs for different target tracks and no unapproved collisions. Their decoded images and PNG bytes excluding the ancillary `tIME` chunk match; their whole-file SHA-256 values differ because that timestamp chunk differs. The production 4-worker DataLoader dry sweep loaded all 33,329 unique training anchors in 4,167 same-domain batches, including two domain tail batches. Evidence and the current formal run status are under `/data/zhouyiqing/tmp/Diffusion_Mamba_HOT/output/` in `v052_audits/` and `v052_gate_report.json`.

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

HOT2023 frames decode as native RedNIR 15, VIS 16, and NIR 25-band cubes, with no cross-domain spectral padding. Each microbatch contains one domain. The same frame reader pairs the cube with its official FalseColor JPG by frame ID, converts BGR to RGB, and returns the two representations separately. HSI and FC crops share one geometry; FC is normalized for the verified ImageNet-pretrained ViT, and spatial padding is zeroed after normalization. The manifest has physical band order but no measured wavelength values, so metadata marks the ordinal as unknown wavelength. Crop uses a continuous origin and ceil-quantized side. Training search crop is centered on a jittered current GT box; the target is `cx,cy,w,h` normalized to that crop. Test search crop is centered on the previous prediction and does not use current GT. The model sees native HSI and paired FC for template and search, band masks and metadata, and causal visual state; targets and audit sidecars stay in the Actor.

The template determines four soft spectral slot assignments. Search availability renormalizes each slot but search pixels do not change its identity. A missing template band uses a learned missing descriptor and known band metadata, never a fabricated template measurement. The Actor advances visual state once for each real search, weights clip loss by real search count, and omits padded frames from supervision.

## Verification and outstanding work

The v052 target-environment unit suite passed 69 tests; real three-domain GPU batch-8 preflights, the production-sampler batch-8 preflight, and a separate two-epoch synthetic supervisor/watcher lifecycle passed. Those diagnostic batches and synthetic predictions are not HOT2023 validation scores. The formal 30-epoch v052 run has started under `output/dmhst/KPF4_HOT2023_seed0_v052`; its loaded, forwarded, and optimizer-consumed anchor ledgers become available only after each real epoch completes. Current evaluation retains the historical project OPE protocol; an independently verified official HOT2023 scorer is unavailable.
