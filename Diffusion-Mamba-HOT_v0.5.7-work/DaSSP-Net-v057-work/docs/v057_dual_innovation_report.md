# DaSSP-Net v0.5.7 双创新模块工程交付记录

## 修改范围

工作树：`DaSSP-Net-v057-work`。源码基线来自本机
`/data/zhouyiqing/tmp/HyperDasspSMP/DaSSP-Net`，保留原版训练入口、数据划分、尺寸和 OPE 脚本。

新增/修改：

- `lib/config/vipt/config.py`：新增 `MODEL.MAMBA` 和 `MODEL.DIFFUSION`，默认均为关闭。
- `experiments/vipt/dm_hot_deep_all.yaml`：从 `deep_all.yaml` 复制，保持原 DATA/TRAIN/TEST/BACKBONE/HEAD，开启六个可选扩展模块。
- `lib/models/layers/cs_mamba.py`：`CrossSpectralMambaBlock/Adapter`；可选 `mamba_ssm.Mamba`，否则双向 depthwise 1D convolution；零初始化 `alpha` 和输出投影；可选 mem state、confidence gate、reset。`temporal_tokens` 在每个 block 后参与门控交互，序列切换时同时清空兼容的 `_mem_state`。
- `lib/models/layers/diffusion_head.py`：条件响应图扩散训练和确定性 DDIM 少步推理；支持 prev score map、训练期随机丢弃、early exit、零初始化 `beta_fuse`。
- `lib/models/vipt/dm_hot_wrapper.py`：统一 token enhancement、score-map refinement 和 temporal reset。
- `lib/models/vipt/vit_ce_prompt_all.py`：归一化后的 backbone token 可选经过 CS-Mamba；状态在 batch 间 detach，避免跨 batch 反向图连接。
- `lib/models/vipt/ostrack_prompt.py`：可选 refiner 接入、推理时替换 score map、`prev_score_map` 透传、reset 接口和 strict=False 权重审计摘要。
- `lib/train/actors/vipt.py`：使用 CENTER Gaussian target 计算 `loss_diff`，按配置权重累加并写入 `Loss/diff`。
- `scripts/smoke_test.py`：合成张量验收用例。

后续扩展：

- `lib/models/layers/hivit_prev_fusion.py`：CSSTrack 风格波段分组伪彩先验和上一搜索 Token 融合；HiViT 权重独立 `strict=False` 审计。
- `lib/models/layers/hivit_prev_fusion.py`：增加 `TemporalTokenInteractor`，支持显式上一帧 token、置信度门控、模板锚定写回、detach 和 reset。
- `lib/models/layers/moe_tm_adapter.py`：无显式域标签的 Top-K Transformer/Mamba 混合旁路与 `loss_moe_lb`。
- `dm_hot_wrapper.py`：串联 HiViT prior、prev-search memory 和 HybridMoE。
- `ostrack_prompt.py`：搜索 token 旁路接入、可选上一帧 token 透传、冻结比例审计。
- `dm_hot_wrapper.py` / `ostrack_prompt.py`：接入 `TEMPORAL_INTERACT`，将模板 token 作为状态写回锚点，序列 reset 同步清空该缓存。
- `experiments/vipt/dm_hot_full_temporal.yaml`：在不改外围数据/入口协议的前提下开启 Mamba、Diffusion、HiViT prior、prev-search、TemporalTokenInteractor 和 HybridMoE，使用本地真实 `ViPT_all.tar`。
- `docs/figure_flow_map.md`：记录输入分轨、token 旁路、SST-Mamba、CD-Refiner 的实际流向、形状、冻结属性和未验证项。
- `lib/test/tracker/vipt.py`：序列初始化时清空所有跨帧状态，checkpoint 改为 `strict=False` 审计加载。
- `lib/train/trainers/ltr_trainer.py` / `lib/train/trainers/base_trainer.py`：按
  `MODEL.ANTI_OVERFIT.USE_EMA` 维护、保存和恢复 EMA shadow；不启用时训练状态格式与旧版一致。
- `lib/config/vipt/config.py`：增加 `TEST.USE_EMA=False`；`dm_hot_deep_all.yaml` 显式开启 EMA OPE 选择，
  但旧 checkpoint 没有 `ema_net` 时自动回退到 `net`。
- `lib/train/base_functions.py`：HiViT Prompt/Adapter/Interaction 保持可训练主体，冻结
  `group_proj`/`merge`；将 `group_prompt` 从普通 prompt 参数组排除，避免同一参数重复加入 AdamW。

## 参考源码依据

外围接口按本机 DaSSP-Net 基线中的真实实现保留：

- `lib/models/vipt/vit_ce_prompt_all.py` 的 ViPT backbone/token layout；
- `lib/models/vipt/ostrack_prompt.py` 的 CENTER head、`search_feature_map` 和 `build_viptrack`；
- `lib/train/actors/vipt.py` 的 Gaussian heatmap、GIoU/L1/focal loss；
- `tracking/train.py` 及 `tracking/test_hsi_mgpus_all.py` 的训练和多 GPU OPE 入口；
- `experiments/vipt/deep_all.yaml` 的 HOT 数据集、模板 128、搜索 256、训练超参数。
- 本地真实 HiViT/SST 参考文件：
  `/data/zhouyiqing/tmp/DiffusionHyperTrack/BiSSTDiffTrack-25B/lib/models/diffusionhypertrack/hivit_backbone.py`、
  `sst_token_interaction.py`、`native_spectral_adapter.py`。核对到的真实接口包括
  `HiViTTrackingBackbone.forward(template, search)`、`load_pretrained()` 的前缀规范化、
  `freeze_parameters()/freeze_audit()` 和 `SpatialSpectralTemporalTokenInteraction`。

两个新增模块没有改写上述数据或训练协议，只在已有 token 和 score-map 接口上增量挂接。
当前工作区可核验的真实基线是本机 DaSSP-Net 源码及其 HOT2023 压缩包。当前工作区没有名为
`DaSSP-Net-main/` 的目录；`domain_batchnorm.py`、CSSTrack/SSTtrack/HyperTrack
  原始源码也未找到（`domain_adapter.py` 仅为当前 DaSSP 既有符号）。因此本报告只把新增实现描述为接口级、低侵入旁路，
没有宣称与这些项目的具体函数逐行等价。
- 本地 HiViT 完整主干的双输入/512 维协议与当前 DaSSP 的单 HSI 旁路/768 维 token（box head 输入 768、输出 256）不兼容，
  本轮没有替换 ViPT 主干；HiViT 仅以分组旁路、Prompt/Adapter/Interaction 和严格审计方式接入，完整主干接入仍为 `UNVERIFIED`。

## 实际验收

以下命令在 `SSTtrack_newenv` 中实际运行：

```bash
/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python -m compileall -q DaSSP-Net-v057-work/lib DaSSP-Net-v057-work/scripts
PYTHONPATH=DaSSP-Net-v057-work /data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python DaSSP-Net-v057-work/scripts/smoke_test.py
```

实际结果：`smoke_test: PASS`，覆盖 Mamba 前向/反向、扩散训练 loss/反向、DDIM 1/2/3 步、状态 reset、
两个开关关闭时的恒等路径以及 EMA 更新公式；还覆盖 `temporal_tokens` 连续帧缓存/清空、
HiViT 冻结主体、Prompt/Adapter/Interaction 梯度、错误形状 checkpoint 过滤、prev-search reset、
HybridMoE 路由及 `loss_moe_lb` 反向，以及 DMHotWrapper 中 T=1→T=2→reset 的递推路径。

扩展后的 smoke test 还实际覆盖了波段分组先验输出、独立部分权重的 `strict=False` 加载、连续 prev-search token 缓存/reset、HybridMoE 路由和负载均衡损失反向。

另执行了 enabled 配置的完整 `ViPTrack` 合成前向：输出 `pred_boxes=(1,1,4)`、`score_map=(1,1,16,16)`，score map 全部有限；连续两帧和 reset 均可运行。使用 `deep_all.yaml` 且两个开关关闭时，固定随机种子构造的两份模型输出逐元素相同，最大差值为 `0.0`。

本轮另用本地 `/data/zhouyiqing/tmp/HyperDasspSMP/DaSSP-Net/pretrained_model/ViPT_all.tar`
  实际构建 enabled 模型并执行冻结/优化器审计：HiViT `group_proj`/`merge` 可训练项为空，
  `group_prompt`、`adapter_*`、`interaction*`、`fuse` 均保持可训练；AdamW 只有 1 个去重参数组，
  69 个参数张量无重复，`model_optimizer_audit: PASS`。构建日志真实报告 ViPT 权重
  `missing=335, unexpected=330`，其中包含原始 HSI prompt 与 VIS prompt 键差异；未把这些键误报为新 HiViT 权重成功加载。
  CPU 合成模块前向/反向仍由 smoke test 覆盖，不把该审计当作 HOT2023 训练结果。

`tracking/train.py --help` 与 `tracking/test_hsi_mgpus_all.py --help` 也在同一环境中通过，
仅验证入口可导入，不代表已经启动训练或 OPE。

新增 `dm_hot_full_temporal.yaml` 已实际解析，六个扩展开关均为 `True`，模板/搜索尺寸仍为
128/256；全开配置 CPU 构建和 optimizer 去重审计通过。

## 权重审计

已有加载路径继续使用 `strict=False`。新增报告打印 missing/unexpected 数量及前 8 项，并区分 `dm_hot.*`、`backbone.cs_mamba.*` 新模块键；HiViT 独立加载还会先过滤同名同形状键并报告 matched/mismatched，避免把形状不兼容误报为成功。没有在本轮伪造或改写任何 checkpoint，也没有宣称新模块已经由预训练权重训练。

## 消融配置矩阵

| 配置 | MAMBA | DIFFUSION | DDIM steps |
|---|---:|---:|---:|
| Base | False | False | - |
| +CS-Mamba | True | False | - |
| +CD-Refiner | False | True | 1/2/3/5 |
| Full | True | True | 1/2/3/5 |

矩阵只定义可复现实验开关，不代表本轮已经获得任何 OPE 数值。

## 运行命令

训练仍使用原版入口和数据协议，例如：

```bash
cd DaSSP-Net-v057-work
CUDA_VISIBLE_DEVICES=1 /data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python tracking/train.py \
  --script vipt --config dm_hot_full_temporal --save_dir <new_output_dir> --mode single
```

多 GPU OPE 仍使用原版：

```bash
CUDA_VISIBLE_DEVICES=1 /data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python \
  tracking/test_hsi_mgpus_all.py --yaml_name dm_hot_full_temporal \
  --dataset_name HOT23VAL --threads 1 --num_gpus 1
```

按用户要求检查了 GPU 1 启动条件，但本次检查时 `nvidia-smi` 报告无法与 NVIDIA driver 通信，
`torch.cuda.is_available()` 为 `False`、device_count 为 `0`，因此未启动训练进程；当前未发现项目训练或评估进程，
历史输出和权重未修改。GPU 1 恢复后可直接使用 `dm_hot_full_temporal` 配置启动。
本次启动门禁记录保存在 `output/dmhst/KPF4_HOT2023_seed0_v057_full_temporal_gpu1/formal_launch_gpu1.log`。

## 已知风险

- 服务器没有可用 GPU，尚未取得真实 HOT2023 训练曲线或 OPE 指标。
- `mamba_ssm` CUDA kernel 不可用时会走卷积回退；该路径已在 smoke test 中覆盖。
- `dual_axis` 当前作为接口保留值，实际扫描仍采用稳定的双向序列回退；未宣称其为已完成的额外方法。
- `beta_fuse` 初始为零，启用模块的初始响应与 base score map 一致；需要正式训练后才能评估增益。
- HiViT 分组先验、prev-search memory 和 HybridMoE 默认关闭；开启时仅旁路参数进入优化器，原始 ViPT prompt/Transformer 仍按冻结策略处理。
- `HiViT_PRIOR.FUSE_INIT=0` 时，旁路初始输出是零残差；smoke 的梯度覆盖将融合标量和零输出投影临时设为微小正值，生产配置仍保持零初始化。
- HybridMoE 的 attention 专家和 HSI 分组卷积会增加显存与延迟；Top-K=1 是默认低成本设置，长序列或多 GPU OPE 应先用少量序列测 FPS。
- EMA shadow 会额外占用一份模型参数显存；若显存不足，可将 `MODEL.ANTI_OVERFIT.USE_EMA=False`，
  或在配置中关闭 `TEST.USE_EMA`。本轮未在缺少 NVIDIA 驱动的服务器上测量其实际开销。
