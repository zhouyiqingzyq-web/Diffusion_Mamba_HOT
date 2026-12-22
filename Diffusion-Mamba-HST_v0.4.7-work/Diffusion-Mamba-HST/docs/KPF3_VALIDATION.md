# KPF3 execution and validation record

## Source and environment

The project package has no Git metadata, so `git status` and a repository commit are unavailable. The v0.4.7 work tree was copied from the isolated v0.4.4 source without `runs/`; original v0.4.1 and v0.4.4 code, historical weights and logs were preserved. The reviewable source comparison is `runs/v047_source_diff.patch`. The active Conda environment is `SSTtrack_newenv`: Python 3.9.0, PyTorch 2.7.0+cu126, native mamba-ssm 2.2.5 and causal-conv1d 1.5.2. `pyproject.toml` now declares Python >=3.9 after the actual Python 3.9 regression suite passed. Four NVIDIA RTX 4090 GPUs are visible; physical GPU 3 was free before launch and is mapped to `cuda:0` by `CUDA_VISIBLE_DEVICES=3`.

## Data and functional checks

- The rebuilt HOT2023 manifest `runs/hot2023_manifest_v047.json` is byte-identical to the previously verified manifest (SHA-256 `cb2ae6d7eebb394367ed2d0181afa5866368376ca7116d0f0b4fe1ae055dd436`). Full hash/decode audit in `runs/v047_full_audit.log` passed: 196 sequences, 61,977 decoded frames, no unresolved cross-split collision or coordinate warning. It matched exactly the user-confirmed 71 shared-frame/different-target pairs and 11 independent same-name recordings. `runs/v047_protocol_coverage.json` reports 109 training sequences/33,547 frames and 87 validation sequences/28,430 frames. The training clip index has 33,107 eligible anchors, as previously audited under the same manifest and sampler.
- `runs/v047_all_tests_after_geometry.log`: all 59 unit/regression tests passed under the actual Conda Python 3.9. Tests cover the new full-grid feature/memory shapes, invalid-band NaN masking, all named parameter gradients, independent template and decoder cache parity, causal state gradients, configuration rejection, and prior historical behavior. `runs/v047_kpf3_unit.log` has the initial four KPF3 tests.
- `runs/v047_synthetic_train_watch/`: two synthetic CPU/reference epochs, two independent completed evaluations and successful supervisor status. These are integration diagnostics, not HOT2023 trained scores.
- `runs/v047_native_preflight.json`: one real HOT2023 batch4×3 search train/update and streaming prediction with native CUDA; finite loss 4.6113, gradient norm 38.6682, training peak allocated 6159.8 MiB, four decoder calls.
- `runs/v047_native_domains.json`: RedNIR, VIS and NIR each completed real batch4 native forward/backward/optimizer update and two causal predictions. All losses and gradients were finite. Training augmentations intentionally dropped some physical bands; the raw domain layouts remain 15/16/25 bands.
- `runs/v047_long_online_smoke.log`: random-initialized KPF3 ran 501 consecutive frames of a training VIS sequence with finite image-space boxes. The random tracker expanded to the whole image; this is a numerical/protocol check, not a tracking score.
- `runs/v047_spatial_padding_audit.json`: 12 real training crops across 15/16/25-band domains were decoded and checked with the same output-pixel-center geometry as `crop`; 8 had padding, all crops were finite. The spatial mask is a diagnostic sidecar (`True` means padding), not a model input or supervision filter.
- `runs/v047_epoch1_coverage.json`: read-only KPF3 seed-0 epoch-1 index audit covered all 33,107 eligible anchors exactly once across all 109 training sequences. Every valid search candidate appeared at least once as an anchor or earlier context; the domain search-use counts were 19,026 RedNIR, 56,127 VIS and 24,168 NIR. This checks the deterministic sampler identity, not a completed training epoch.
- `runs/v047_native_profile.json`: random-initialized native KPF3 on synthetic 25-band tensors, 3 warmups and 10 measured repetitions, 4 NFE: 3,583,123 parameters, mean model prediction 52.69 ms (18.98 FPS), peak allocated 136.83 MiB. Separately synchronized diagnostics measured 21.21 ms/frame context and 13.49 ms/denoise call. Profiler reported 9.31 billion supported-operation FLOPs; selective scan/custom CUDA and other unregistered operations are omitted, so this is not complete FLOPs. Template initialization and image decoding are outside this model-only timing.
- `runs/v047_first_frame_profile.json`: the same diagnostic model/input measured 52.87 ms for a first frame including template stem and 51.21 ms for a frame with the independent template stem cached (10 repetitions each). These are model-only times; data decoding/cropping and end-to-end FPS are not measured here.
- `runs/v047_conda_list.txt`, `runs/v047_pip_freeze.txt` and `runs/v047_pip_check.log` record environment packages; `pip check` found no broken requirements. The available `nvcc` command is CUDA 11.8, while the already working PyTorch runtime is CUDA 12.6. No package installation or compilation was needed.

The old v0.4.4 KP3 run stopped during epoch-3 evaluation after a nonfinite prediction at `validation/HSI-RedNIR/dice2` frame 422; its supervisor terminated training. The old logs and three weights remain untouched. KPF3 adds only an image-coordinate validity bound for its own online predictions; training labels and historical tracker behavior are unchanged.

## Formal run

The only new official run is `runs/hot2023_KPF3_seed0_v047`, a symlink to `/tmp/dmhst_kpf3_v047_zhouyiqing_20261221` on a separate filesystem with about 436 GB free at launch. The `/data` filesystem had only about 2.2 GB free. `/tmp` may be subject to host cleanup or reboot policy, so completed artifacts must eventually be copied to durable storage when space is available. No existing file was deleted to free space.

Before training children launched, `resolved_config.yaml`, `parameter_inventory.json` and `source_snapshot_sha.json` were written to that run directory. The native model has 435 named parameter tensors totaling 3,583,123 trainable parameters. The aggregate SHA-256 of the relevant Python/YAML/pyproject source snapshot after the audit CLI compatibility update is `952a75a278443ea89d1409223296474e1b8ea834ea8d5359434670a338ac25a1`; this is a local source identity, not a Git commit.

`runs/v047_launch_formal.sh` started tmux session `dmhst_v047_kpf3` on 2026-12-21 at 22:38 CST. The supervisor PID is 1488314. Full-data audit and both actual GPU preflights passed; `processes.json` records the training child PID 1501722 and independent watcher PID 1501723. Effective CLI: native CUDA, physical GPU 3 exposed as `cuda:0`, same-device independent train/watch processes with `--allow-same-device`, batch4, grad accumulation4, seed0, 30 epochs, validation NFE4. A host-process check confirmed both children live; `train.log` recorded the first real optimizer update in epoch 1 (4 batches, 16 samples). At that check there was no epoch checkpoint or formal validation result. Current status must be checked from live files before quoting a later epoch or metric.

```bash
tmux list-sessions
cat runs/hot2023_KPF3_seed0_v047/supervisor_status.json
tail -n 10 runs/hot2023_KPF3_seed0_v047/supervisor.log
tail -n 10 runs/hot2023_KPF3_seed0_v047/train.log
tail -n 10 runs/hot2023_KPF3_seed0_v047/watch.log
cat runs/hot2023_KPF3_seed0_v047/evaluation/epochs.csv
df -h /tmp /data
```

Completion requires 30 immutable checkpoints and 30 independently completed validation directories and rows with matching checkpoint/manifest identities. No formal KPF3 performance claim is made before those artifacts exist.
