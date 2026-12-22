# v0.2.0：高光谱基线增强、参考依据与受控实验协议

## 1. 版本定位

独立研究平台，不继承其他私有跟踪项目。v0.1 A/B/C/D/S/E 系列保留，用于维持原有实验语义。新增 H0—H3 与 HB 系列、J 消融；仅在同一系列中做 Diffusion × Mamba 因子比较。H 系列尚无真实 HOT 指标，不能预定最终架构或宣称超越任何参考方法。

## 2. 文献与公开代码核对

以下为对照阅读路径，不是对论文完整方法的复现。代码为独立实现，不打包原项目源码、权重、数据及结果。文件行号是所核对版本的定位线索，远程仓库后续变动可能改变行号。

| 公开研究 | 学习内容 | 核对代码 | 本工程落地 |
|---|---|---|---|
| DaSSP-Net, Pattern Recognition（[论文](https://www.sciencedirect.com/science/article/pii/S0031320325000494)，[源码](https://github.com/hscv/DaSSP-Net)） | 空谱 prompt 与 RGB 预训练表示的结合、不同传感器域适配 | `lib/models/vipt/vit_ce_prompt_all.py`（约 218–268 与 313 行后）；`lib/models/vipt/domain_adapter.py`（约 41–56）；`lib/models/layers/patch_embed.py` | 共享原生波段 stem、连续光谱元数据适配（不按数据集 ID 分支）、逐层组特征条件注入；可选冻结标准 ViT 空间先验 |
| CSSTrack, Pattern Recognition（[论文 DOI](https://doi.org/10.1016/j.patcog.2025.113005)，[源码](https://github.com/hscv/CSSTrack)） | template/search 联合相关性分组；共同波段选择；前一搜索帧隐式 token 传递；多项定位监督 | `CSSTrack-HOT2020/lib/models/csstrack/csstrack.py`（约 32–104、179–249）；`CSSTrack-HOT2020/lib/train/actors/csstrack.py`（约 57–93） | 联合软分组（不复现硬排序三波段组）；固定模板、三搜索帧因果视觉 token；中心热图、L1/GIoU |
| HyperTrack, IEEE TCSVT（[论文 DOI](https://doi.org/10.1109/TCSVT.2025.3600907)，[源码](https://github.com/supertyd/HyperTrack)） | 原生波段适配及条件交互，模板/在线模板/搜索输入；15/16/25 波段处理 | `lib/models/HyperTrack/HyperTrack_online.py`（约 53–101、369–453、719–860；Transband/Bandsgate）；`lib/models/HyperTrack/HyperTrack.py`（约 186–249） | 多尺度原生波段共享表示、template/search 两方向同层更新、波段掩码、传感器元数据残差适配；不复制在线模板更新规则 |
| HoTMoE, IEEE TMM（[论文 DOI](https://doi.org/10.1109/TMM.2025.3535339)，[源码](https://github.com/supertyd/hotmoe)） | 相关波段分组与专家选择；带辅助损失的定位训练 | `lib/train/actors/hotmoe.py`（约 87–114）；`lib/models/hotmoe/ostrack_prompt.py`（约 44–65、86–95） | 原创组级 Top-k 小专家分发、负载均衡辅助项、运行时记录实际分发数量。未在核对文件中确认其完整稀疏路由实现，不能称为精确源码复现。 |

## 3. 数据流及实现文件

模板 Z、当前搜索 X（B,C,H,W），每样本有效波段 mask，波长元数据（物理波长已知时 nm/1000；未知时相对顺序+known flag）。
1. `dmhst/hsi.py::BandStem`：共享逐波段 patch 投影和可选半 patch 尺度卷积及池化，不需要硬编码成 3 波段 RGB。有效波段全保留；无效填充在投影前清零。默认同批可有 15/16/25 波段（填充至 max_bands=32）。模板与搜索需属于同一传感器并使用一致波段排列。
2. `PairSpectralGroups`：中心加权模板描述、全搜索描述、差值、波长及 mask 构建联合描述。softmax 生成 C×G 的共享分组矩阵；模板/搜索分别有效性归一化；G 默认 4，**每组不限定波段数**。全波段加权聚合与组级融合结果叠加。组质量均衡项仅防止空组，不保证发现真实物理谱簇；需检查质量、熵、组间冗余。
3. `SensorAdapter`：实际波段数、均值、范围和已知波长比例映射至残差仿射调制，不以传感器名称决定网络分支。
4. `LocalCrossBlock`：标准 MHA 以原始同层模板/搜索特征双向更新；每层加入组级 prompt、局部深度卷积与 FFN。默认深度 2。不是双向扩散，也不是 Mamba 的时序状态。
5. `VisualTemporal`：4 个固定长度视觉 token（学习查询+上一帧状态），前次 token read 当前搜索，write 由视觉特征聚合新 token；没有可靠性阈值、参考框、追踪框状态写入、长短期缓存。训练逐搜索帧 BPTT，测试按帧一次更新。状态是注意力式隐式视觉状态；它与 Mamba 在单次去噪序列内的选择性 SSM 状态明确区分，不宣称官方 Mamba 跨视频帧 cache 已实现。
6. `Tracker`：密集中心热图 + 中心单元相对偏移和宽高的五通道连续状态，以 grid cell 为坐标系，非 anchor/reference boxes。峰值处监督，Focal、L1、GIoU；扩散预测 x0，训练随机扩散时刻，推理 DDIM NFE=1/2/4/8；回归扩散约束仅作用于真值中心位置。每帧 context（含视觉 token）只算一次，后续 NFE 重复解码器。H0/H1 同形状确定性直接预测。
7. `SparseGroupExperts`（H3_moe）：每样本每组经共享 router 选 4 个小 MLP 中的 2 个，模板和搜索共享分发，仅选中者执行 expert 前向，含负载均衡项。没有声称低延时：非连续分发、GPU 同步及小 kernel 开销需实测。
8. `SpatialPrior`（H3_prior）：可选软相对波段伪色，外部本地标准 timm 风格 ViT 权重（默认 ViT-B/16 尺寸和 12 层），匹配 patch/pos/QKV/MLP/norm 及层数量才接受；主干冻结，投影更新。没有真实校准 RGB 的声明；默认不启用，不自动下载。 checkpoint 记录外部权重 SHA256 和全部模型状态。对公开 DaSSP 的启发不是复制其 ViPT 权重布局。当前只用合成权重验证加载、冻结、重载；未用真正 pretrained 权重验证。

训练：`ClipDataset` 按过去→现在顺序随机选择三帧（可不连续），固定先于所有搜索帧的模板；每个搜索裁剪由之前有效 GT 加随机扰动，不读取当前/未来 GT 构造条件；当前 GT 仅训练监督。波段 dropout、光谱增益和水平翻转在同一 clip 同步。历史框只在 HB trajectory 等明确对象中使用，与视觉状态分开。测试围绕上一帧预测定位；只第一帧 GT 参与跟踪。新序列清零状态，不跨序列共享。

## 4. 对照与消融

| ID | 共享基线 | 解码器 | 目标 |
|---|---|---|---|
| H0 | enhanced | Transformer，直接 | 五通道中心响应 |
| H1 | enhanced | Mamba，直接 | 相同 |
| H2 | enhanced | Transformer，DDIM | 相同 |
| H3 | enhanced | Mamba，DDIM | 相同 |

H0–H3 除 mixer 与 mode 外模型配置相同，训练配置、clip、增强与评估相同（不同 mixer 参数量不完全相等）。A0–A3 仅用于原平台参照：由于训练和头部也变化，不能简单将 A→H 全部增益归因编码器。H3_legacy 保持 H 训练协议，回退原 encoder 和原字段头，是**整体包**对照；H3_field 单独检验头。H3_no_time 仍使用多帧 clip、相同数据采样，只关闭视觉 token。其余 J 组一次关闭一个增强项。H3_prior 单独运行，因资源成本与外部权重不同不纳入基础因子对照。

| J ID | 干预 |
|---|---|
| H3_no_group | 原生有效波段均值聚合，无软分组 |
| H3_no_sensor | 不使用元数据 adapter |
| H3_no_time | 不读取/写入视觉状态 |
| H3_no_multiscale | 单尺度 stem |
| H3_shallow | cross depth 2→1 |
| H3_field | 回退密集绝对 box field |
| H3_moe | 加组级稀疏小专家 |
| H3_legacy | 回退原表示与定位方案，保持 H 数据协议 |
| H3_prior | 加冻结外部 ViT；必须显式指定有效本地权重 |

HB 系列在增强统一基线上重用 B1d/B1（box）、B3d/B3（latent）、B4d/B4（residual）、B5d/B5（trajectory）、B6（训练扩散、推理直接）的对象/模式。H1/H3 对应直接/扩散响应。不同对象应同时验证直接控制、参数和计算量；codec 只能 train 拟合并冻结。不要直接比较不同维度输出的噪声损失数值。

## 5. 代价统计与限制

以 N_z,N_x 为模板/搜索 token 数，C 为 padded band count，D 为维度，G 为组数，K 为视觉 token 数，L 为交互深度，S 为解码 NFE。
- shared band stem：内存随 B×C×(N_z+N_x)×D 增长；当前会计算 padded channels 的卷积后屏蔽，并未做压缩有效波段 kernel。
- 分组聚合近似 O(B×C×G×(N_z+N_x)×D)，双向 cross attention 近似 O(L×N_z×N_x×D)，视觉 read/write 近似 O(K×N_x×D)（省略投影、batch 等常数）。
- 局部 depthwise conv 近似线性。Mamba 的选择性 scan 序列长度项近似线性，而 Transformer self-attention 序列长度为二次项；但 Mamba 还有投影、状态维、双向扫描与 kernel 启动代价，H 增强编码器也有 attention，**整网不能声称线性复杂度**。
- 推理每帧近似 T_context+S×T_decoder+T_sampling/postprocess；H context 不因 NFE 重复。profile 分别输出 total/trainable params、实际 decoder calls、模型端/端到端 FPS 和 P95、CUDA 峰值、可选 partial FLOPs；`--breakdown` 另一次诊断性计时分 context/denoise，不混入主延迟；`--bands` 指定有效波段数。Profiler 只覆盖有实现的操作，不能宣称完整 native Mamba GFLOPs。
- H 默认 microbatch=4、grad_accum=4（名义 16 个 clip，每 clip 3 帧），最后不足 accumulation 窗口也更新。损失含归一化和均衡项，累计梯度并不严格等价于一次性大 batch。24GB GPU 显存、AMP/native Mamba 兼容性未证实；先统一 preflight 再调整。
- 训练没有引入任何真实 HOT 或论文发布的权重，synthetic/dev 指标只验证流程；不能用其值推断最终最优方法。

## 6. 决策顺序

(a) 完成真实数据审计、native Mamba 检验；(b) H0–H3 同设置 3 seeds、NFE=1/2/4/8，paired AUC interaction 与 DP20、置信区间、速度显存 Pareto；(c) HB 不同扩散对象的直接/扩散配对；(d) 对候选开展 J 与局部参数/计算匹配消融，含确定性重复 refinement；(e) 冻结设置后 sealed test 与跨域复现。也可保留 A0–A3 原系列为背景。测试集不能用于选择 NFE、超参或 checkpoint。若无增益，报告负结果，不预定 H3 必胜。
