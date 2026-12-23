# v0.5.4 DaSSP ViPT migration evidence

## Source and boundary

The local DaSSP-Net reference is `/data/zhouyiqing/tmp/Qwen-DasspNet/upstream/DaSSP-Net`, commit `dd78e70e9abd1b3f340d442819927bef8a26c593`. The checkout has uncommitted changes; the only one affecting a copied model file removes two diagnostic prints in `lib/models/vipt/vit_ce_prompt_all.py`. `dassp_source/SOURCE.md` records the copy and import changes. The referenced checkout has no LICENSE file; the copied source is kept for local research and must not be redistributed before upstream terms are checked. The target v0.5.3 R3 source tree has no Git metadata, so this migration is isolated in a separate directory and config rather than identified by an invented target commit.

| Actual reference | Observed behavior | v054 use and limit |
| --- | --- | --- |
| `experiments/vipt/deep_all.yaml`, `lib/models/vipt/vit_ce_prompt_all.py:vit_base_patch16_224_ce_prompt_all` | ViT-B/16, 12 blocks, deep HSI prompts; source config prunes at blocks 3/6/9 | Same backbone class and prompt path. CE keep ratio is 1.0 at each location to retain KPF4's dense 8×8/16×16 grids. |
| `lib/models/layers/patch_embed.py:PatchEmbed_HSI` | Native HSI Conv3d over `[B,1,C,H,W]`, spectral kernel 3, spatial stride 16 | Receives true 15/16/25 band cubes, never synthetic 32 bands. |
| `lib/models/vipt/vit_ce_prompt_all.py:Prompt_block_New`, `lib/models/vipt/domain_adapter.py:Jing_conv_task` | Prompt and domain-specific adaptation throughout the visual stream | Modules are retained from source. They are **randomly initialized and trainable** with the available prior. |
| `lib/models/layers/attn_blocks.py:CEBlock` | Can remove search tokens | Parameters retained, actual pruning disabled. Forward checks all tapped token counts and `removed_indexes_s`. |
| `lib/models/vipt/ostrack_prompt.py` | Original task uses its own box head and checkpoint wrapper | Head is excluded; four ViPT layer taps enter trainable 768→128 bridges and existing KPF4 native group, Mamba, diffusion and localization modules. The old KPF4 bidirectional ViT/group interaction is replaced by a one-way bridge. |
| DaSSP `lib/train/base_functions.py` and `experiments/vipt/deep_all.yaml` | Prompt-focused training | Verified loaded spatial core is frozen; new HSI prompt, domain adapter and KPF4 modules remain trainable. Existing KPF4 optimizer, scheduler, full-anchor sampler, trainer and OPE entry points are used. |

The initialization file is `/data/zhouyiqing/tmp/HyperDasspSMP/DaSSP-Net/pretrained_model/ViPT_all.tar`, SHA-256 `9bbc343b7df1e3e0da779932131cdab6885795646d3b9bc70fa1f36c5bb14b30`. The user confirmed that this is a ViPT initialization and was not trained on HOT2023 validation. Its original training data and creation date are not independently established. The loader matches 152 target tensors (148 spatial core, 4 position); 254 target tensors remain missing, 420 source tensors unused and no matched shape conflicts occur. It checks all required core keys, finiteness and four post-load tensor equalities. HSI Conv3d, deep prompts and domain adapter receive no weights from this file. This is a partial, category B initialization, not a fully pretrained DaSSP HSI tracker.

FC uses the existing paired FalseColor JPG and ImageNet spatial-core normalization. HSI uses the current KPF4 reader's declared `value_scale`; this differs from DaSSP's per-frame/per-band preprocessing and is not claimed equivalent. FC and HSI share the crop geometry. The source selects VIS=0, NIR=1, RedNIR=2 by native band count, as verified in its `forward_features_hsi`. Validation never enters the training loader.

## Actual checks before formal launch

- `SSTtrack_newenv` compiled the new Python modules and passed `python -m unittest discover -s tests -q`: 89 tests.
- Real HOT2023 training anchors 0 (RedNIR), 6374 (VIS), and 25193 (NIR) each completed a native GPU one-frame actor forward/backward/optimizer step. HSI Conv3d, deep prompt, domain adapter, bridge, native stem, temporal module and decoder had finite nonzero gradients in each case. Losses were 17.4277, 20.2799 and 24.1931 respectively; these are diagnostic one-step losses, not formal epoch results.
- An actual batch of 8 RedNIR clips with 21 real search frames completed forward/backward/optimizer; peak allocated CUDA memory was 10,510 MiB. The corresponding 25-band NIR batch completed with 13,588 MiB. These measured allocations exclude other processes and do not guarantee future batches' peak memory.
- A diagnostic untrained checkpoint reloaded through `load_tracker`, then tracked three real validation frames from `validation/HSI-RedNIR/ball&mirror9`. Three boxes were finite with positive size and the two predicted frames made four decoder calls each. This establishes entry-point integrity, not tracking performance.
- The pre-existing KPF4 crop, diffusion and causality tests are included in the 89-test suite. No full validation OPE score is claimed before a formal epoch checkpoint exists.

Normal training builds the full HOT2023 training anchor index and loads/validates current images in DataLoader workers on demand. It does not run a pretraining full-decode or full-hash audit. The historical paired data audit may be passed by path and checked for matching manifest identity; it is optional. Actual anchor coverage is recorded at each completed epoch. Validation is reserved for the independent watcher.
