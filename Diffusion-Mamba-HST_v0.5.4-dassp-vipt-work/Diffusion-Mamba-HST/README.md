# Diffusion–Mamba–HST v0.5.3 R3

KPF4 uses a native band HOT2023 training pipeline. Its model method remains independent; this R3 tree changes only general engineering. The historical R2 source, weights, logs, and results remain in their own directory. [R3 execution record](docs/v053/R3_execution.md) gives verified status and source comparisons.

## Environment and data

Use the existing `SSTtrack_newenv` environment. On this server the interpreter is `/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python`. The project is run from this source checkout; YAML files are resolved relative to it. `pip install -e .` is optional. CUDA training additionally needs compatible `mamba-ssm` and `causal-conv1d` native extensions.

For the isolated DaSSP ViPT migration, see [v054 source and validation evidence](docs/v054_source_alignment.md). From this checkout, use the same supervisor with `--config experiments/dmhst/hot2023/kpf4_dassp_vipt_v054.yaml`, `--prior-weights /data/zhouyiqing/tmp/HyperDasspSMP/DaSSP-Net/pretrained_model/ViPT_all.tar`, and a fresh `--out /data/zhouyiqing/tmp/Diffusion_Mamba_HOT/output/dmhst/KPF4_HOT2023_seed0_v054_DaSSP_ViPT`. The prior initializes the compatible spatial ViPT core only; the HSI modules are newly initialized.

The manifest declares physical HOT2023 `training` and `validation` roots, indexed raw/FalseColor pairs, ground truth, and sensor metadata. The current manifest is `../../Diffusion-Mamba-HST_v0.5.2-work/Diffusion-Mamba-HST/runs/hot2023_manifest_v052.json` relative to this project. The active recipe is `experiments/dmhst/hot2023/kpf4_v053.yaml`: KPF4, 30 epochs, batch 8, gradient accumulation 2, NFE 4, native 15/16/25 channels. `training` supplies all eligible anchors; `validation` supplies every OPE sequence. No separate validation split is carved out of training.

Normal startup checks configuration and manifest metadata. Dataset workers decode each current batch on demand. Pair identity and full decode audits are optional standalone tools, reused from historical matching reports where available. Training records actual anchor coverage at the end of each epoch. Every immutable epoch checkpoint is evaluated by a separate watcher process.

## Commands

Run from the project root. Replace manifest, prior and output paths if your local layout differs. Check the GPU allocation before launch; do not share a card with another full run without capacity evidence.

```bash
PY=/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python
MANIFEST=../../Diffusion-Mamba-HST_v0.5.2-work/Diffusion-Mamba-HST/runs/hot2023_manifest_v052.json
RECIPE=experiments/dmhst/hot2023/kpf4_v053.yaml
PRIOR=/data/zhouyiqing/.cache/torch/hub/checkpoints/mae_pretrain_vit_base.pth
RUN=../../output/dmhst/KPF4_HOT2023_seed0_v053_R3

# One training process. The variant, batch, workers, epochs and NFE inherit YAML.
$PY -m tracking.train --manifest "$MANIFEST" --config "$RECIPE" --prior-weights "$PRIOR" --out "$RUN/checkpoints" --device cuda:0

# Preferred independent training + epoch watcher. Use an empty, distinct RUN.
$PY -m scripts.train_and_watch --manifest "$MANIFEST" --config "$RECIPE" --prior-weights "$PRIOR" --out "$RUN" --train-device cuda:0 --eval-device cuda:1

# Evaluate a specific complete checkpoint independently.
$PY -m tracking.test --manifest "$MANIFEST" --checkpoint "$RUN/checkpoints/epoch_001.pt" --out "$RUN/manual_epoch_001" --split validation --device cuda:1 --nfe 4

# Recompute metrics from saved predictions without running the model.
$PY -m scripts.recompute_metrics --manifest "$MANIFEST" --evaluation "$RUN/evaluation/epoch_001" --out "$RUN/recomputed_epoch_001.json"

# Regenerate plots from an existing completed evaluation.
$PY -m tracking.analysis_results --run "$RUN" --epoch 1

# Draw selected saved prediction and GT boxes on official FalseColor frames.
$PY -m scripts.visualize_predictions --manifest "$MANIFEST" --evaluation "$RUN/evaluation/epoch_001" --sequence 'validation/HSI-RedNIR/ball&mirror9' --frame-index 0 --frame-index 25 --out "$RUN/preview_rednir"

# Resume from the latest immutable epoch checkpoint, with matching source and config.
$PY -m scripts.train_and_watch --manifest "$MANIFEST" --config "$RECIPE" --out "$RUN" --train-device cuda:0 --eval-device cuda:1 --resume "$RUN/checkpoints/epoch_001.pt"

# Inspect progress and profile separately.
tail -f "$RUN/train.log" "$RUN/watch.log"
$PY -m tracking.profile --help
```

The resume command must name the actual latest checkpoint. Do not pass external prior weights when resuming. Use `python -m tracking.train --help`, `python -m scripts.train_and_watch --help`, and `python -m tracking.test --help` for all switches. An existing R2 checkpoint must be evaluated with its original R2 source because the checkpoint stores a strict source digest.

## Results

The watcher writes `evaluation/epoch_NNN/metrics.json`, per domain and sequence CSV, raw prediction CSV, standard tracking text, plots, and `.complete.json`. Treat metrics as complete only when `.complete.json` exists. The primary AUC and DP20 use sequence means over legal scored frames; `ostrack_hot2023_compatible` is a separate reference style metric and has not been certified against an official HOT evaluator. `scripts.summarize` accepts `--run-id` to prevent mixing runs that share variant, NFE and seed. Historical material is archived at [the previous README](docs/README_v053_R2_historical.md).
