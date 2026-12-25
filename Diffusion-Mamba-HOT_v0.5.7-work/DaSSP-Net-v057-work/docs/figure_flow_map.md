# v0.5.7 HOT 时空谱流向图（SMPTrack 式版式）

本文档只记录当前工作区实际存在的接口和张量协议。它不是对外部
CSSTrack/SMPTrack 代码的逐行复刻；本地缺失项均标为 `UNVERIFIED/MISSING`。

```text
Z_t (B,C,128,128) ─┐
                   ├─ ViPT/DaSSP frozen backbone ─┐
X_t (B,C,256,256) ─┘                              │
X_{t-1} tokens (optional) ────────────────────────┤
prev_score_map (optional, B,1,16,16) ─────────────┤
                                                   ▼
                  search tokens (B,256,C=768)
                                                   │
       BandGroupedHiViTAdapter (optional, B,256,768)
       Prompt/Adapter/Interaction trainable; grouped body frozen
                                                   │
       PrevSearchTokenFusion (optional, gated, detached in eval)
                                                   │
       TemporalTokenInteractor (optional, gated recurrent cache)
       template tokens anchor the next state; reset on sequence switch
                                                   │
       HybridMoETMAdapter (optional, zero-gated Top-K experts)
                                                   ▼
                  encoded search tokens (B,256,768)
                                                   │
       CrossSpectralMambaAdapter / SST-Mamba (optional)
       bidirectional depthwise Conv1d fallback if mamba_ssm unavailable
                                                   ▼
       CenterPredictor / box head
       base score_map_ctr: (B,1,16,16), boxes: (B,1,4)
                                                   │
       SST-Guided ConditionalDiffusionScoreRefiner (optional)
       S: feature map + base score; C: grouped prior; T: SST tokens/mem state
       FiLM joint modulation, CFG train-drop/inference guidance, DDIM 1/2/3/5
                                                   ▼
       refined score_map_ctr (B,1,16,16)
       written to _prev_score_map for the next frame (detached in eval)
```

## 实际文件与状态

| 阶段 | 当前文件/符号 | 形状与状态 | 冻结/可训练 |
|---|---|---|---|
| 数据入口 | `tracking/train.py`, `tracking/test_hsi_mgpus_all.py` | DaSSP 原始 Dataset/Sampler/DataLoader 协议 | 外围协议未改动 |
| Backbone | `lib/models/vipt/vit_ce_prompt_all.py` / `VisionTransformerCE` | template/search token；搜索主干为 256 tokens，通道由实际 backbone 决定 | 原 Transformer 与原适配器默认冻结 |
| 分组先验 | `BandGroupedHiViTAdapter` | HSI `(B,C,H,W)` → `(B,N,C)` | `group_proj/merge` 冻结；Prompt/Adapter/Interaction 可训练 |
| 帧间 token | `TemporalTokenInteractor` | 当前搜索 token与缓存同形；默认 eval detach | 零初始化 `fuse`；置信度门控、模板锚定写回 |
| 混合旁路 | `HybridMoETMAdapter` | `(B,N,C)` → `(B,N,C)`，可返回 `loss_moe_lb` | 零初始化残差；仅旁路参数可训练 |
| 编码收口 | `CrossSpectralMambaAdapter` | `(B,N,C)` → `(B,N,C)` | 零初始化 `alpha`；`mamba_ssm` 不可用时卷积回退 |
| 解码 | `ConditionalDiffusionScoreRefiner` | feature map + score map → `score_map_ctr` | `loss_diff` 仅训练；`beta_fuse=0` 初始等价 |
| reset | `ViPTrack.reset_temporal_state()` | 清空 wrapper、Mamba、prev token、prev score map | 序列切换调用 |

## 写回规则

1. 评估时 `TemporalTokenInteractor` 通过置信度门控更新 `temporal_tokens`，默认
   `detach()`；不会整包覆盖历史状态。
2. `CrossSpectralMambaAdapter` 每个 block 使用历史 token 门控交互，结束时写回
   `_temporal_tokens` 和兼容的 `_mem_state`。
3. `forward_head_map()` 在扩散推理后把去噪后的 `score_map_ctr` 写入
   `_prev_score_map.detach()`，作为下一帧候选。
4. 训练期间内部 cache 不跨 batch 自动写回；如需序列递推，调用方可显式传入
   `prev_search_tokens`/`prev_score_map`，并由随机丢弃避免历史捷径。
5. `dm_hot_deep_all.yaml` 使用 `SEARCH.NUMBER=3`。`ViPTActor.train_t3_temporal`
   在一个 batch 内按 `t=0,1,2` 顺序调用网络，首帧前 reset，并对写回 token/响应图
   使用 detach；三帧定位、扩散和 MoE 辅助损失取平均。
6. `HSI_train_all` 的 16/25/15 波段样本保持同域 batch：外层 loader 取 1 个
   `TrackingSampler` item，item 内部抽取 16 个同域样本，避免跨波段 stack；有效 batch
   仍为 16，不做零填充或域标签透传。

## 未验证与回退

- 当前工作区没有 `DaSSP-Net-main/` 同名目录；完整 HiViT 主干和独立 HiViT 权重未找到，
  因而只接入安全分组旁路，完整双输入 HiViT 替换仍为 `UNVERIFIED/MISSING`。
- CSSTrack、SSTtrack、HyperTrack、HoTMoE、SMPTrack 原始源码未在本地发现，不能声称逐行对齐。
- `mamba_ssm` CUDA kernel 不可用时使用本地双向 depthwise Conv1d 回退；`dual_axis` 当前是
  保留配置值，实际仍走稳定回退扫描。
- FiLM/CFG/模板-光谱软引导均是本地新增接口，没有在本地发现 SMPTrack/HiViT 原始实现，
  因此外部逐行对齐状态仍为 `UNVERIFIED/MISSING`；权重只使用当前 ViPT/DaSSP 文件。
