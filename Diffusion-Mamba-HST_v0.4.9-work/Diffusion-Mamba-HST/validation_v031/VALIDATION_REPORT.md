# v0.3.1 layout regression

CPU-only synthetic data, Python 3.12 / torch 2.7.1+cpu:

- 34 unittest methods passed including original v0.3 tests, actual Actor forward/gradient, legacy API, per-sequence reset, and direct-script training entry (stdlib profile-shadowing regression).
- 84 of 84 non-pretrained variants exactly matched v0.3.0: configuration, input tensors, initialized weight tensors, scalar loss, parameter gradient tensors, 2-step online prediction and state, decoder call counts (tensor bytes SHA256). Pretrained branches only mock tested as before.
- Real v0.3.0 synthetic checkpoint KT3 epoch1: v0.3.1 produces identical two DEV prediction CSV files; both versions continue from the same checkpoint to epoch2, saving exactly equal model and optimizer tensors/config. Actual new profile completed.
- Canonical matrix CLI completes K1 training + DEV evaluation + profile using tracking.* subprocess commands.
- Package builds wheel and a clean target installation can load bundled YAML, construct KT3, and instantiate lib.train.actors.DMHSTActor. Original source-root paths supported.
- No real HOT data, native Mamba CUDA or actual pretrained backbone validation; no performance claim. Earlier validation folders are historical CPU synthetic records.
