# Diffusion–Mamba–HST v0.4.0: KT3+（配置名 KP3）

## 1. 版本目标与边界

以用户选定的 KT3 为主线，而不是重新创建 SST-SAMTrack 或 BiSSTDiffTrack 的衍生模型。原始 KT3/K0–K3/KT0–KT3、扩散对象及其它历史实验配置保留。新版本的四组对照 KP0–KP3 使用完全相同的增强编码、跨帧 SSM、局部响应目标及训练条件，仅改变 mixer/mode。**KP3 是选定的研发主线，不是已实验证明的最终最佳模型。** 旧 KT3 的 checkpoint 可继续显式训练、推理；不能直接把旧 KT3 权重当作 KP3 训练完成的权重。

## 2. 结构总览（实际调用顺序）

```mermaid
flowchart TD
 Z[固定模板 Z: B×32×128×128] --> STEM[共享原生波段多尺度 BandStem]
 X[当前搜索 X: B×32×256×256] --> STEM
 META[有效波段 mask / 波长] --> STEM
 STEM --> G[模板搜索联合软分组 G=4 + 全波段残差]
 G --> F[位置与传感器适配]
 G --> GM[组级特征 Zg / Xg 保留]
 F --> B1[LocalCrossBlock 1 双向匹配]
 GM --> P1[GroupPromptInteraction 1]
 B1 --> P1
 P1 --> B2[LocalCrossBlock 2 双向匹配]
 P1 --> P2[GroupPromptInteraction 2]
 B2 --> P2
 P2 --> R[读取上一状态 token]
 S[上一帧 conv / SSM / token] --> R
 R --> OBS[每个光谱组独立 query 池化 + 模板组描述]
 GM --> OBS
 OBS --> STEP[4 路因果 SelectiveStep]
 S --> STEP
 STEP --> CUR[新的 4 个 token 回读到当前特征]
 R --> CUR
 STEP --> NEXT[缓存当前状态到下一帧]
 CUR --> C[条件 F: B×256×128]
 C --> D[4 层 Conditional Mamba Decoder]
 NOISE[加噪响应场 / 纯高斯初始化] --> D
 TIME[扩散时间嵌入] --> D
 D --> R0[干净响应场 16×16×5]
 R0 --> BOX[argmax + offset/wh → 原图 xywh]
 BOX -.下一帧裁剪.-> X
 NEXT -.下一帧.-> S
```

注意：视频时间 i 和扩散步 k 是独立维度。图中循环表示跨帧状态和下一帧搜索裁剪；DDIM 解码器内部另有 4 次默认迭代。

### 2.1 原生空谱分支：渐进组级提示

- 不固定波段数、不强制伪彩转换。BandStem 仍共享 patch=16 与细尺度 8 的逐波段投影，保留 wavelength / valid mask，max_bands=32。
- PairSpectralGroups 保留四个软分组张量（模板 B×4×64×128，搜索 B×4×256×128）、全波段残差、联合组权重。旧分组 API 默认仍返回过去的六个值。
- 两层 LocalCrossBlock 继续进行模板与搜索双向空间交互。
- 每层后加入 GroupPromptInteraction：将每组模板与当前位置的全波段融合模板相加、规范化，再池化为最多 2×2 个空间键值；每组搜索特征与当前深度融合搜索特征共同形成查询。共享 cross-attention 和共享 FFN 在 B×G 组上处理，保留组级搜索特征并以原组权重聚合。该残差再次提示下一深度。两层间参数独立，同一层组间参数共享。
- 该分支是从组级交互、深层光谱提示出发的原创轻量实现，未复制参考仓库源文件；不是 CSSTrack 的固定 3-band 硬排序或 DaSSP 的伪彩 ViT。学习式残差缩放仅作用于特征，非在线置信度阈值。

### 2.2 光谱条件化跨帧 SSM

令 F_i 为当前融合搜索特征，G_i 为保留的四个组级搜索图，Z_g 为模板组级描述。上一帧状态仍包含 conv、ssm、tokens 三部分。

1. 延续 KT3，旧 tokens 作为键值供 F_i 读出历史信息；首次帧通过结构 valid=false 清零。
2. 4 个 learnable query 与各自的模板组描述相加（模板中心加权描述，不依赖当前目标框），分别在对应组的搜索图 + 全局融合特征上执行 attention pooling，形成 4 个观测向量。
3. 各槽共享 SelectiveStep 参数，沿视频帧因果推进。计算 input projection、因果深度卷积、input-dependent delta/B/C、稳定负 A、FP32 递推和 gated readout。槽间独立 cache，注意这里的 SiLU 门是标准状态空间层机制，不是目标可靠性阈值。
4. 新 tokens 不仅返回下一帧，还通过独立 read_current 注意力回读当前 F_i。因此最后一个搜索帧的定位损失也可以监督当前 SSM 递推；状态更新依然不依赖解码结果、不依赖 GT/box score、不依赖 DDIM 次数。
5. 默认 K=G=4、D=128、inner=128、d_state=8、d_conv=3。conv=B×4×128×2，ssm=B×4×128×8，tokens=B×4×128。B=1 FP32 持续视觉 cache 共 22 KiB。动态配对软分组的索引可跨帧变化，模板组描述有助于保持槽语义但不保证物理波段组严格恒定；通过后续真实实验评估。
6. Temporal SSM 为独立可微 PyTorch 功能式递推；空间 Mamba 使用配置指定官方 native 或独立 reference，禁止通过后端替换复用权重。

### 2.3 Conditional Diffusion Mamba Decoder

保持 KT3 的四层 layerwise decoder，输入 Linear(5→128)+F，逐层视觉 FiLM 与扩散时间调制，3×3 depthwise spatial conv、row/column 蛇形交替、双向空间 Mamba、逆排列和 FFN。每层视觉 affine 投影只依赖条件 F，每搜索帧计算一次并复用；时间嵌入及 Mamba 去噪仍每个 DDIM 步计算。缓存不更改网络数学结构和权重，训练保持梯度；未引入额外 Reference Box、候选框模板或人为置信度门。

**局部响应场：** 仍用五通道 x0 目标 [2H−1, dx, dy, 2w−1, 2h−1]，H 为 Gaussian heat、最近网格强制为 1。新目标只在真实中心的 dx、dy 均能被 [-1,1] 网格单位偏移表达且 visible 时赋予几何真值；背景四通道为中性零。这样避免旧目标在背景重复全局宽高并带有饱和中心方向编码。不是新 anchor。两个维度使用同一网格单位定义，几何监督覆盖所有可准确解码中心的邻近格。响应场外目标保留纯负样本，推理仍只取 heat argmax。

**目标损失：** Focal + 5×L1 + 2×GIoU；扩散 x0 MSE 按 heat 前景/背景、局部 geometry、背景 geometry 分开归一化，后者为 0.1 权重；再加既有 group balance/entropy loss（0.01 router 权重）。前景用连续 Gaussian heat 加权（不设推理阈值）。无有效目标时 geometry loss 为 0。旧目标消融为 KP3_old_target，同时恢复旧几何监督和旧 MSE（目标/损失配套，不能当单因素只换目标的归因）。

**时间步训练：** 75% uniform(0..999)，25% 从 4 个默认 DDIM 网格时刻均匀采样（默认 999/666/333/0）；仍然每个搜索帧一次去噪训练，不把多步推理展开为训练。KP3_uniform 关闭混合采样。推理 NFE 可以独立扫 1/2/4/8。

### 2.4 工程效率与在线

- OnlineTracker 首帧只缓存固定模板的预分组 BandStem/spectral tokens，pair spectral grouping、双向模板搜索交互及组级提示仍随搜索帧重新计算。不缓存搜索依赖的跨帧模板特征，不改模板，不把未来 GT 传入模型。
- 每个序列初始化清除状态、模板 cache、RNG。视觉 affine cache 每帧失效，跨帧 state 每帧更新一次，与 NFE 无关。
- KP3_no_cache 权重结构和 KP3 一致；建议针对同一 checkpoint 用 profile --disable-cache 做效率诊断，而非当作必须重新训练的准确率消融。
- profile 单独报告 template_cache_bytes、visual_cache_bytes、平均/95p 延迟、实际 NFE、参数、CUDA peak（若可用），torch profiler FLOPs 只覆盖支持算子，非完整 Mamba GFLOPs。缓存初始化不计入稳态 profile，OPE 单独测端到端逐帧耗时，初始化帧从默认 OPE 指标排除。

## 3. 代码职责

| 文件 | 修改内容 |
|---|---|
| configs/kt3_plus.yaml | KP 系列与完整消融配置 |
| lib/models/dmhst/backbones/group_interaction.py | 组级深度空间匹配、共享轻量 cross-attention |
| lib/models/dmhst/backbones/hsi.py | 可选组特征保留、逐层提示、模板 stem cache |
| lib/models/dmhst/layers/temporal.py | 组级观测、模板条件 query、当帧状态读回 |
| lib/models/dmhst/decoders/conditional.py | 可复用视觉 affine projection |
| lib/models/dmhst/tracker.py | context 组装、条件缓存、去噪不重复编码 |
| lib/train/actors/dmhst.py | 局部响应 GT、可解码位置监督、分通道损失、混合 timestep |
| lib/train/trainers/trainer.py | loss component 日志、CLI 默认 KP3（底层 load API 仍 A0） |
| lib/test/tracker/dmhst.py | 模板 cache、状态生命周期 |
| lib/test/analysis/profile.py | cache bytes、相同权重 cache off benchmark |
| scripts/run_matrix.py, summarize.py, preflight.py | KP/KPA/KPX、交互项、预检 |
| tests/test_kt3_plus.py | 新增 9 项结构及数值测试 |

## 4. 实验配置

- KP0/1/2/3：固定 group-aware SSM + 组级提示 + 局部表示，对照 Transformer/Mamba 与 direct/diffusion 两因素（direct 不使用 diffusion loss/采样）。
- KPA：KT3、KP3、KP3_no_group_prompt、KP3_no_group_state、KP3_no_current、KP3_old_target、KP3_uniform。各自同训练协议重新训练，不用测试时删模块冒充消融。
- KPX：KP3、KP3_gffn、KP3_spec、KP3_balanced、KP3_moe、KP3_sc；默认关闭 gated spatial FFN、spectral SSM、MoE、自条件；域均衡为独立控制。KP3_gffn 将标准时间调制 FFN 换为近似等线性参数预算的局部门控 FFN（channel projection → 3×3 DWConv → GELU 一支乘另一支 → projection）；这是网络内部通道计算，不是置信度阈值，不与其它选项混合。KP3_spec 是沿波长排序的逐波段**全局描述** Mamba 残差；不声称逐像素全空谱体积扫描。
- 保留原 B/HB/KB 等扩散对象配置，不混入 KP 的固定响应场比较。待 KP 与 KT3 基础结果明确后再适配成对 object controls。
- 仍使用固定早期模板，训练 3 个有序、可不连续搜索帧；上一有效 GT 扰动裁剪，当前 GT 仅监督；推理连续帧、上一预测裁剪。HOT2023 三域统一数据入口采用 mask/wavelength；官方 validation 若为测试集，必须映射为 test，不用于选模。

## 5. 验证与限制

真实 HOT 结果、GPU native Mamba、真实显存、真实速度和泛化表现仍未验证。当前提供 CPU reference synthetic 检查及保留的旧实验。具体证据见 validation_v04/。训练采用 B=4、grad_accum=4 的有效 batch=16 clips（每 clip 3 搜索帧），并非显存中同时驻留 B=16；是否改为真正 batch16 须 GPU preflight。默认不加载任何预训练权重，不能与采用有监督预训练先验的其他方法直接作同资源假设。

参见 SOURCE_AUDIT_V04.md 与 CODEX_SERVER_TASK_v04.md。
