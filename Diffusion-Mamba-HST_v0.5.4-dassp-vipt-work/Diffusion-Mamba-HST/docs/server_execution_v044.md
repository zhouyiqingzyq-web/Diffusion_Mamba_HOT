# Server execution v0.4.4 (2026-12-21, Asia/Shanghai)

## Source and environment

The original v0.4.1 package and its live v0.4.2 run were left untouched. v0.4.4 code is isolated under `Diffusion-Mamba-HST_v0.4.4-work/Diffusion-Mamba-HST`. Neither package directory is a Git repository; source comparison is `runs/v044_audit/source_diff_noindex.patch`. The training environment is `/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python`, PyTorch 2.7.0+cu126, mamba-ssm 2.2.5 and causal-conv1d 1.5.2. Current Conda/pip snapshots are in `runs/v044_audit/`; `pip check` reported no broken requirements. No dependency was installed this round.

The verified HOT2023 manifest is the existing v0.4.2 file with SHA-256 `cb2ae6d7eebb394367ed2d0181afa5866368376ca7116d0f0b4fe1ae055dd436`. Supervisor re-audited all 61,977 decoded frames across 196 sequences and accepted only the user's 71 exact shared-frame exceptions plus 11 confirmed independent same-name recordings. The training split has 109 sequences and 33,107 eligible anchors; validation has 87 sequences. No third split or random validation loader is used.

## Verification

- 55 local tests passed: `runs/v044_audit/unit_tests.log`.
- Old `past_gt` data output matched exactly on four fixed real HOT2023 anchors; two CPU/reference epochs had identical loss, all 193 model tensors and optimizer state. Epoch 1 → resume → epoch 2 also matched uninterrupted training exactly: `runs/v044_audit/parity_report.json`.
- Explicit GT jitter was tested with workers 0 and 2, deterministic seed/epoch, distinct causal frames and a template decoded once per clip. Sampled crop distribution and band counts: `runs/v044_audit/data_processing_diagnostics.json`.
- Three real NIR/RedNIR/VIS native CUDA batches completed forward, backward and update with finite loss and gradients. A 68-frame real validation online smoke check changed future GT/visibility and obtained identical predictions: `runs/v044_audit/preflight_domains_native.json`, `preflight_online_native.json`.
- Two-epoch CPU synthetic train+watch produced two complete checkpoint/evaluation pairs: `runs/v044_audit/synthetic_train_watch/`. Those scores and random-weight online smoke scores are diagnostics, not HOT2023 trained results.
- Read-only epoch-1 sampler audit covered all 33,107 eligible anchors and every valid training search candidate at least once across 109 sequences: `runs/v044_audit/data_index_coverage_epoch1.json`.

## Live formal runs

v0.4.4 started through `runs/v044_audit/run_formal_kp3_tmux.sh` in tmux `dmhst_v044_kp3`; it uses physical GPU 3 exposed as `cuda:0`, native Mamba, seed 0, batch 4, grad accumulation 4, 30 epochs, NFE 4 and same-device independent watcher. The effective config is `configs/hot2023_gt_jitter_v044.yaml` with `data.search_crop_mode=gt_jitter`, center jitter 1.0 area-scaled uniform range and scale jitter 0.1 log-Gaussian std. Both supervisor preflights passed and child processes launched. At the last direct process check, supervisor PID 1251784, train PID 1270897 and watcher PID 1270898 were alive; `supervisor_status.json` state was `running`. Epochs 1 and 2 generated immutable checkpoints; epoch 3 was training. The watcher completed epoch 1 validation across all 87 sequences, 0 skipped, 28,330 scored frames. Its sequence-mean AUC was 0.0730942291, DP20 0.1194447564, OSTrack-compatible AUC 0.0771093092, and measured end-to-end FPS 8.5924. The completed artifact has a checkpoint SHA-256 matched in `.complete.json` and `evaluation/epochs.csv`; watcher has started epoch 2. These are observed first-epoch values, not final model evidence or a performance conclusion. This is a time-stamped observation, not a promise that processes will remain alive.

The retained v0.4.2 `past_gt` run remained active in tmux `dmhst_v042_kp3` with supervisor/train/watch PIDs 1209174/1220872/1220873 at the last direct check. It had published epochs 1 and 2, started epoch 3 and completed epoch 1 validation. That first old-strategy validation result was sequence-mean AUC 0.0452184787, DP20 0.1652210162 and OSTrack-compatible AUC 0.0494284903; see its own `evaluation/epochs.csv`. The two strategies cannot be compared from unequal epochs or one seed.

## Storage and monitoring

At the latest check `/data` had about 3.0 GB free. Each full checkpoint is about 32.75 MB; 29 remaining checkpoints for each of two runs require about 1.9 GB before evaluation artifacts and other filesystem writers. The user was asked for an explicit cleanup directory; no files have been removed. Monitor available space before each new epoch. The training framework will fail explicitly if a checkpoint cannot be saved; it must not report that epoch as complete.

```bash
tmux ls
df -h /data
tail -n 10 runs/hot2023_KP3_seed0_v044/train.log
tail -n 10 runs/hot2023_KP3_seed0_v044/watch.log
cat runs/hot2023_KP3_seed0_v044/supervisor_status.json
cat runs/hot2023_KP3_seed0_v044/evaluation/epochs.csv
```

All paths in the monitoring block are relative to this v0.4.4 package root. Completion requires 30 immutable checkpoints and 30 independently verified validation epoch directories and rows. The present state is `started`, not `finished`.

## Status update: 2026-12-21 20:38 CST

Direct host checks found only the `dmhst_v044_kp3` tmux session. Its supervisor, train and watcher PIDs 1251784/1270897/1270898 were alive. v0.4.4 has immutable `epoch_001.pt` through `epoch_003.pt`; epoch 3 finished with loss 0.5747264322 over all 33,107 samples, and epoch 4 is training. The watcher has published only epoch 1 so far and is processing epoch 2 in a partial directory. The first published validation row still reports 87 sequences, 0 skipped and 28,330 scored frames. No later evaluation is marked complete.

The earlier v0.4.2 observation above is historical. Host checks at about 20:25 CST found no `dmhst_v042_kp3` tmux session or its supervisor/train/watch PIDs. Its `checkpoints` directory had disappeared while epoch 3 was training. The final `train.log` traceback shows `FileNotFoundError` opening `.../runs/hot2023_KP3_seed0_v042/checkpoints/train.jsonl`; the cause of directory removal is not established. Its `supervisor_status.json` still says `running` but is stale. Do not count this run as active or its missing weights as retained checkpoints, and do not restart or reconstruct it without investigating the removal.

`/data` has about 2.9 GB available. v0.4.4's 27 remaining immutable weights need about 0.88 GB, plus its rolling `last.pt`, evaluation outputs and other writers. The user has been asked to provide an absolute path and deletion scope for a cleanable directory; no cleanup has been performed. Do not delete checkpoints, evaluation artifacts or datasets to free space.

## Status update: 2026-12-21 20:51 CST

The independent watcher atomically published validation epoch 2 and started epoch 3. Epoch 2 scored all 87 validation sequences and 28,330 frames with 0 skipped: sequence-mean AUC 0.1021983377, DP20 0.3186355255, OSTrack-compatible AUC 0.1059871146, and end-to-end FPS 9.24796. Its `evaluation/epochs.csv` row and `epoch_002/.complete.json` both contain checkpoint SHA-256 `1baca2a1df3c33a4c5cab33724d1edeaa6bf74d84abb5b961d7877c251e420c3`, which was independently matched against `checkpoints/epoch_002.pt`. Thus 2/30 evaluations are complete; training has 3/30 immutable checkpoints and is in epoch 4. `/data` still has about 2.9 GB available. These early metrics are progress observations, not a final model comparison.
