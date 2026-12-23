# Server execution status, 2026-12-21 (Asia/Shanghai)

Status at 2026-12-21 17:13 Asia/Shanghai: **formal HOT2023 KP3 training running; independent watcher waiting for epoch 1**. Supervisor PID `1209174` persists in tmux session `dmhst_v042_kp3`; train PID `1220872` and watcher PID `1220873` are live, using physical GPU 3 as logical `cuda:0`. The first real optimizer update was logged in epoch 1 after four batches and 16 clips with finite running loss 9.888866. GPU 3 used 1735 MiB at that check. No epoch checkpoint or validation metric had been produced yet. The separate CPU synthetic checks are not research results.

Later live check: epoch 1 reached 500 batches, 2000 clips and 125 optimizer updates, with running mean loss 2.389599. All three PIDs remained alive; train and watcher status files were `running`. This is in-progress training, not an epoch checkpoint or validation score.

## Environment

- Project is a v0.4.1 source directory without `.git`; `git status` and commit are unavailable. To roll back project edits, restore the files listed below from the original v0.4.1 package. No prior checkpoints or logs were removed.
- Required `SSTtrack_newenv` interpreter: `/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python`; Python 3.9.0, torch 2.7.0+cu126. The default tool sandbox has no `/dev/nvidia*` and reports CUDA unavailable; an authorized unsandboxed check sees four RTX 4090 cards and `torch.cuda.is_available()` true. GPU 0/1 had only 5.2/6.6 GiB free, while GPU 2/3 had about 24 GiB free each at inspection. The project declares Python >=3.10, so this environment cannot yet be asserted fully supported even though unit and synthetic checks pass.
- `mamba-ssm` 2.2.5, `causal-conv1d` 1.5.2 and `ninja` 1.13.2 are installed in the required environment without changing torch. The installed causal-conv1d source needed a Python 3.9 type-annotation compatibility edit; its original is backed up. Official Mamba CUDA forward/backward/optimizer passed on GPU 3, and final `pip check` reports no broken requirements. See `runs/env_audit_v042/native_dependency_record.txt` and `native_gpu_smoke.log`.
- The project filesystem was reported 100% used with about 13-14 GiB free. Capacity for 30 immutable checkpoints and evaluation results is unverified.

## HOT2023 data findings

Root: `/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/HOT2023`, with native `training/HSI-{RedNIR,VIS,NIR}` and `validation/HSI-{RedNIR,VIS,NIR}`. The native files are uint16 PNG mosaics, row-major 4x4 for RedNIR/VIS and 5x5 for NIR. The local SST-SAMTrack adapter uses first 15 cells for RedNIR and a 1023.0 divisor. Wavelengths remain unknown. `configs/hot2023.server.yaml` records this observed layout; do not treat it as an approved final protocol.

| Split/domain | Sequences | Frames | Invalid GT frames |
| --- | ---: | ---: | ---: |
| training RedNIR | 15 | 6412 | 23 |
| training VIS | 54 | 18896 | 23 |
| training NIR | 40 | 8239 | 63 |
| validation RedNIR | 11 | 3500 | 3 |
| validation VIS | 46 | 20074 | 6 |
| validation NIR | 30 | 4856 | 4 |

The draft manifest includes 196 native sequences and 61977 native frames. KP3 has 33107 eligible training clips; all 109 training sequences have at least one eligible clip. `car39` and `car40` in training NIR have 16 and 42 leading absent frames; the minimal loader/sampler fix uses their first valid earlier template. Validation first frames remain required to be valid.

The protocol validator now checks the explicitly declared `*-FalseColor` RGB JPEG roots separately from native HSI roots. It reports `training/HSI-VIS-FalseColor/car7` as unpaired and `validation/HSI-VIS-FalseColor/book` as a GT mismatch (frame 303 differs), without placing either RGB view into native training or evaluation. Native GT coverage passed and `runs/hot2023_manifest_v042.json` was published. The remaining full raw and decoded hash audit must finish before formal use.

The path/group audit found 11 VIS sequence names in both training and validation (`basketball`, `board`, `bus`, `bus2`, `car2`, `car3`, `kangaroo`, `pedestrian2`, `rider1`, `rider2`, `toy2`). First frame bytes and complete GT files differ in each pair. The user confirmed on 2026-12-21 that these are independent recordings and all samples should retain the official split. The earlier full decoded audit then found 71 pixel-identical, byte-different pairs between training/VIS/car5 frames 0231–0301 and validation/VIS/pedestrain frames 0001–0071; all 71 GT boxes differ. The user confirmed on 2026-12-21 that these shared images represent two tracked targets and both official samples should be retained. The manifest records only this exact exception and the 11 exact group exceptions; all other raw and decoded content collisions remain failures. Final-manifest audit at `runs/env_audit_v042/full_data_audit_final.log` passed: 196 sequences, 61977 decoded frames, 71 exactly confirmed shared pairs, zero unresolved collisions and zero coordinate warnings. Supervisor is repeating the audit before child launch.

## Checks and changes

- Final current suite: 51/51 pass (`runs/env_audit_v042/unit_tests_final6.log`), including exact shared-frame exception checks. Sequential and four-thread synthetic audit reports matched byte for byte; full actual audit used eight threads.
- Two-epoch CPU synthetic `KP3` supervisor, train and independent watcher passed; `epoch_001.pt`, `epoch_002.pt`, corresponding `.complete.json`, and `evaluation/epochs.csv` are under `/tmp/dmhst_synthetic_check_v042/`. These are synthetic artifacts only.
- Edited `lib/data/manifest.py`, `lib/data/protocol.py`, `lib/train/data/dataset.py`, `lib/train/trainers/trainer.py`, `lib/test/evaluation/metrics.py`, `lib/test/evaluation/runner.py`, `scripts/build_manifest.py`, `scripts/audit_manifest.py`, `scripts/watch_epochs.py`, `scripts/train_and_watch.py`, `tests/test_official_protocol.py`; added `configs/hot2023.server.yaml`, `configs/hot2023_training_validation.yaml` and `scripts/native_mamba_smoke.py`. No model, loss, optimizer, crop size, seed, epoch count, or CUDA backend was changed. Evidence is in `docs/server_source_evidence.tsv`.
- The local SST/OSTrack HOT2023 evaluation code uses inclusive xywh pixel geometry, includes the initialized first frame, and divides by full sequence length including invalid GT frames. The project retains its existing metrics and now emits separately named `ostrack_hot2023_compatible` metrics. Identical-input AUC and DP20 match the original local evaluator functions (`runs/env_audit_v042/official_metric_parity.log`).

## Remaining gates before the authorized formal run

1. Preflight passed twice on the full manifest and the supervisor spawned train/watch children. Monitor `runs/hot2023_KP3_seed0_v042/train.log`, `watch.log`, `train_status.json`, `supervisor_status.json`, `processes.json`, and the three live PIDs. The first `train_progress` optimizer update is present in `train.log`.
2. Monitor GPU 3 and disk headroom. All three domains passed real batch 4 KP3 native forward/backward, optimizer step and online two-frame preflight (`runs/env_audit_v042/preflight_*_native.json`). Approximately 13 GB disk remained at launch; the two-process same-GPU run uses `--allow-same-device`.
3. Continue until 30 immutable checkpoints and 30 independent validation `.complete.json` results reconcile. The project declares Python >=3.10 but the specified environment is Python 3.9; exercised tests and native paths pass, and this mismatch remains documented rather than silently changing the declaration.

Launch and monitoring: `runs/env_audit_v042/run_formal_kp3_tmux.sh` is the actual foreground command inside persistent tmux session `dmhst_v042_kp3`. An initial `nohup` attempt was reaped by the tool launcher before preflight and produced no model artifact; tmux persistence was tested separately before starting the live session. Check with `tmux list-sessions | grep dmhst_v042_kp3`, `cat runs/hot2023_KP3_seed0_v042/processes.json`, `tail -f runs/hot2023_KP3_seed0_v042/train.log`, and `tail -f runs/hot2023_KP3_seed0_v042/watch.log`. The active supervisor source initially left `supervisor_status.json` at `preflight` after child spawn; the three live process identities were checked and the status file accurately set to `running`. The source was then fixed for future launches without restarting this job.

Useful checks: `cat runs/env_audit_v042/path_audit.log`; `cat runs/env_audit_v042/data_summary.json`; `tail -50 runs/env_audit_v042/full_data_audit.log`; `tail -30 runs/env_audit_v042/wheel_download.log`; `nvidia-smi -L` outside the sandbox; `df -h .`. Do not launch until the published manifest passes full content audit.
