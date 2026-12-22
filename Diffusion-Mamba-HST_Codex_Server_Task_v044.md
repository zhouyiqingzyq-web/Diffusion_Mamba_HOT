# Codex 执行任务（修订版 v0.4.4）｜Diffusion–Mamba–HST：SSTtrack_newenv + HOT2023 全量训练与逐 epoch 测试

## 0. 最高优先级与实际执行要求

你是负责该独立科研工程的代码执行代理。本提示词 v0.4.4 覆盖之前的服务器任务提示词；当前代码工程仍以用户提供的 **v0.4.1** 为基线（先核实磁盘/仓库实际版本，不擅自宣称工程已升级到 v0.4.4）；以 KT3 为原始技术路线、KP3 为当前候选主模型。独立于 SST-SAMTrack、BiSSTDiffTrack。不要凭印象重新设计网络或声称 KP3 已优于其他模型。结合已核实的公开代码，检查现有实现、修复有可复现证据的问题、验证，然后实际启动正式训练与独立评估进程。仅输出建议、伪代码、dry-run 或合成数据训练不能算完成正式训练。

本轮重点不仅是 processing/sampler，还要按新增 2B 对整个 lib/train 实施证据驱动的增量重构。先旧行为等价、后数据策略增强，再启动正式训练。

**本任务覆盖之前所有相冲突的环境、数据划分和执行建议：固定使用科研服务器现有 Conda 环境 `SSTtrack_newenv`；允许在该环境内按需安装缺失的项目依赖；数据集固定 HOT2023，`training/` 下全部样本参与训练，`validation/` 下全部样本用于测试/评估；不从 training 再划 dev、val，不额外寻找或增设 test。每个 epoch 保存一个不可覆盖的权重文件，另一独立进程按 epoch 顺序对它进行 HOT2023 validation 测试。** 本文中的“测试”指用户指定的 validation 集 OPE，不是额外盲测集。 validation 不参与参数训练、预训练权重选择、归一化统计拟合等。重复评估同一个 validation 所获得的最佳 epoch 不是独立盲测证据；报告完整逐轮曲线与预声明固定 epoch，若最终根据 validation 选模型必须如实披露。

保留用户已有仓库、历史 checkpoint、训练日志、原始数据及任务；只修改授权工作目录。记录 git status、当前 commit/变更和回滚方法，严禁清除历史结果或杀死其他用户进程。不得向外部平台上传或发送用户数据、当前私有源码、权重及实验细节。

## 1. 源码证据是修改的前置条件（禁止幻觉）

阅读 docs/SOURCE_AUDIT_V04.md 与 docs/SOURCE_AUDIT_V041.md 的固定提交。对计划动的每个模块逐条核查真实 .py 文件（不是标题、README、架构图、摘要、二手博客）。本地有对应公开仓库时用 git rev-parse HEAD、git show COMMIT:PATH、rg -n；如未克隆且网络可用，仅获取对应公开源码。确认许可证，借鉴机制可独立实现，不盲目复制或宣称一比一复现。

必查路线（实际 commit、路径以审计表和可读取源码为准）：
- DiffusionTrack：扩散干净状态/噪声状态、训练时间步、目标分配、DDIM 反向循环、conditioner 与 decoder 分离；注意公开仓库 box 版与论文 point-set 不等价。DeTrack 若没有真实可读官方代码，仅论文参考。
- 官方 Mamba：mamba_simple.py / step、selective scan、卷积状态、输入依赖的 delta/B/C、序列缓存、训练与推理路径；核对 native 与 reference 参数/行为边界，不将自实现 SSM 当作官方核。
- ZigMa、DiM、Diff-Mamba：实际扫描顺序与逆序映射、时间嵌入、条件化调制、局部 FFN、网络处理对象；只移植与跟踪状态相匹配的机制，不直接照搬图像生成目标。
- ODTrack：帧间 track_query 与 online state/stop-grad 语义、训练与测试的时序差异。
- CSSTrack、DaSSP-Net、HyperTrack、HoTMoE：实际波段分组、逐层提示/跨分支交互、模板和搜索编码、帧间信息传播、actor、训练 crop/sampler、测试 crop/Tracker、checkpoint/评价入口；HyMamba 源码不可读取时仅标论文参考，不补造源码。
- 工程：CSSTrack 完整 lib/train（详见新增 2B）、test_epoch.py 与四个 HST 的 base_trainer.py 等。实际保存间隔见 v0.4.1 审计；不得声称他们都有自动 watcher。

创建 docs/server_source_evidence.tsv，每一实际改动对应：项目/仓库 URL、commit、blob SHA（可得时）、文件、函数/类、确切行区间、实际观测、推断/本项目设计、现有模块和具体 diff、最小验证命令及实际输出路径。状态区分 verified_source / paper_only / unavailable / independent_design。访问失败就记录错误，不得写“已阅读”；缺乏依据的模块暂不修改，先保留基线。只允许证据支持的功能修正或经控制的独立消融。禁止虚构论文/引用、函数、数据路径、维度、预训练参数兼容性、GPU、指标、日志、测试通过或进程运行情况。

## 2. 模型代码逐层核查和保持科学控制

按 lib/models -> lib/train/actors -> lib/train/data -> lib/train/trainers -> lib/test/tracker -> lib/test/evaluation 顺序追踪真实调用关系，输出每层实际 shape、mask、dtype、device、状态读写时刻及对应代码。确认所有模块 genuinely called，而非只在配置或示意图出现。

- 原生波段输入、valid band mask、实际波长（未知应明确 unknown）、组级 prompt、模板与搜索条件编码；切勿将 15/16/25 波段强制伪彩丢失信息或凭空指定波长。保持软组与全波段路径。
- KP3 的空谱组级时序状态；训练允许按时序先后不连续抽帧（目前 3 搜索帧），同一序列使用过去模板。当前搜索 GT 允许仅用于训练 jitter crop 的构造和监督，不能作为显式预测条件；不能用未来帧或未来标注；详见新增 2A；梯度能沿组状态传播。推理逐帧、按上一帧预测中心裁剪，状态每帧更新一次、序列间重置，不能在 DDIM 内每步推进视频时间状态。
- 核实 KP3 实际扩散对象是局部五通道响应场 x0，不是 HSI 图像重建、box 历史或任意 latent。核对 x_t、时间步、视觉条件、条件 cache、输出和监督 shape；验证扩散 schedule 与推理 NFE，初始化及逐步去噪的可重复性、局部几何解码。不能把直接回归和 diffusion 用完全不同的共享特征或训练损失作虚假协同结论。
- 整体架构源于 KT3 与此前有依据的增强；原 KT3 和 KP0–KP3、KPA、KPX、KB 保留。无新的 Anchor/Reference Box、经验置信门、阈值更新长短期记忆、测试时真值回退。普通中心裁剪不等同于新增候选 anchor。
- 检验缓存 on/off 数值等价、state reset、无未来标注、native/reference 各自用途、有限梯度、参数更新、无未使用或意外冻结的关键参数，推理无训练梯度。若发生错误，保存最小复现，再实施最小修正；写回真实测试，避免故意放宽断言。
- 不随意改学习率、优化器、裁剪尺度、随机种子、clip sampling、训练轮数、loss 权重；如更改，写出实际原因和对照，统一四组配置。

## 2A. 保留并落实上一轮重点：依据 CSSTrack 等真实源码重构高光谱数据处理与时序采样

### 2A.1 已核查的公开实现及证据边界（逐条复核）

下表是本轮真实获取的固定 commit 的 .py 文件；以下机制为源码观察后的归纳，并非宣称原项目全部复现或适合直接复制。CSSTrack 的依据是仓库内 **CSSTrack-HOT2020** 分支目录，不能冒充 HOT2023 专用实现；对猜测的 CSSTrack-HOT2023 路径获取返回 404，不作存在性断言。HOT2023 适配主要同时核对 DaSSP-Net 的三域加载代码、HoTMoE 与 HyperTrack 的实际读取方法，再以科研服务器的物理数据为准。

| 项目及固定源码位置 | 已观察到的机制 | 本工程采用或不采用 |
| --- | --- | --- |
| [CSSTrack processing.py L69–154](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/train/data/processing.py#L69-L154) | STARKProcessing：模板/搜索分别配置尺寸、区域系数、中心与尺度扰动；同次联合随机变换；裁剪时同步变换目标框和 padding attention mask；序列输出堆叠；检查无有效空间的样本。 | 采用 processing 与几何工具分离、GT-jitter 训练裁剪、联合变换、有效区检测；不硬编码 RGB/16 stride，不采用无界重采样。 |
| [CSSTrack processing_utils.py L12–143](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/train/data/processing_utils.py#L12-L143) | 正方形裁剪尺寸基于目标面积平方根及区域因子，边缘补齐、resize、返回 padding mask 及归一化 xywh 标签。 | 用现有 PyTorch 多波段 grid_sample 几何实现相同思想；保持本工程归一化 cxcywh，不混用两套像素中心约定。 |
| [CSSTrack sampler.py L42–177](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/train/data/sampler.py#L42-L177) | TrackingSampler 取可见帧、因果间隔及 gap 扩展，返回模板与搜索，再调用 processing；其实际实现把概率重设为单数据集、随机有放回选择帧、按 samples_per_epoch 长度且循环尝试。 | 借鉴 visible/valid、causal、max_gap 和 sampler→processing 调用分层；**严禁复制有放回随机抽样、固定总量抽样、无界 while 或单域写死**。搜索帧不重复、绝对时间顺序、训练索引每轮全量遍历。 |
| [CSSTrack base_functions.py L11–98](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/train/base_functions.py#L11-L98) | 从 cfg 配置 jitter/size/factor/模板搜索帧数、训练变换和 DataLoader；该版本存在仅取首数据集、独立 val loader 和 drop_last=True。 | 只采用配置驱动与 loader/processor/sampler 分层，拒绝旧划分、首域限制、丢尾批。 |
| [CSSTrack transforms.py](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/train/data/transforms.py#L181-L338) | 张量转换、亮度变换、归一化及 bbox/attention mask 水平翻转。 | 转换为任意波段 CHW；不做 RGB 灰度化、BGR 交换、ImageNet 三通道归一化。 |
| [CSSTrack hsi3d.py L54–185](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/train/dataset/hsi3d.py#L54-L185) | HSI3D 读取序列框、可见标志、图像路径；X2Cube 将马赛克重组为光谱立方体，_get_frames 在该目录使用 4×4。 | 核对原始马赛克→cube 与 GT 对齐方法；不能把 4×4、实际通道顺序或路径照抄到 HOT2023 三域。 |
| [DaSSP-Net processing.py L71–137](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/train/data/processing.py#L71-L137) / [sampler.py L61–182](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/train/data/sampler.py#L61-L182) | ViPTProcessing 的 jitter、joint 变换、裁剪及 sequence 堆叠；TrackingSampler 的因果可见帧与样本组装。 | 借鉴接口和分支一致性；本工程保持全波段及覆盖式索引，不复用其固定采样总量。 |
| [DaSSP-Net base_functions.py L31–181](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/train/base_functions.py#L31-L181) / [hsi3d.py L104–182](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/train/dataset/hsi3d.py#L104-L182) | HSI_train_all 实际创建 VIS、NIR、RedNIR 三个 HSI3D 数据集；读取实现按域使用 4×4/5×5，并把伪彩与 HSI 拼接。 | 参考三域组织、有效 annotation 与马赛克转换；不复制私有/硬编码路径，不把拼接伪彩当作原生物理波段。 |
| [HoTMoE processing.py L71–137](https://github.com/supertyd/hotmoe/blob/ed43b0dd03fd1643d5fd136d6c1f95aeb5b27d04/lib/train/data/processing.py#L71-L137) / [hsi3d.py L100–161](https://github.com/supertyd/hotmoe/blob/ed43b0dd03fd1643d5fd136d6c1f95aeb5b27d04/lib/train/dataset/hsi3d.py#L100-L161) / [base_functions.py L121–188](https://github.com/supertyd/hotmoe/blob/ed43b0dd03fd1643d5fd136d6c1f95aeb5b27d04/lib/train/base_functions.py#L121-L188) | HotMoEProcessing 标准 jitter/crop，数据读取显式含 15/16/25 波段相关分支并拼接 RGB（Red-NIR 使用 16 通道重组后切去末通道）；cfg 连接 loader。 | 复核实际传感器通道映射，不把这段切片当成跨数据集通用校准；保留原生 15/16/25 与有效波段 mask。 |
| [HyperTrack processing.py L158–281](https://github.com/supertyd/HyperTrack/blob/dfec0fbb02a0435a3620daf390a27c8a3739cbfc/lib/train/data/processing.py#L158-L281) / [sampler.py L61–175](https://github.com/supertyd/HyperTrack/blob/dfec0fbb02a0435a3620daf390a27c8a3739cbfc/lib/train/data/sampler.py#L61-L175) / [whisper.py L110–166](https://github.com/supertyd/HyperTrack/blob/dfec0fbb02a0435a3620daf390a27c8a3739cbfc/lib/train/dataset/whisper.py#L110-L166) | hypertrackProcessing 的 jitter/联合增强与 proposal 方法；Whisper 读取 valid、visible、occlusion/cover，帧读取由 sensor type 适配。 | 采用有效框与可见性分开、域适配、裁剪一致处理的思想，不引入 negative proposals、Anchor 或 Reference Box。 |

服务器记录每处确切 commit、blob SHA 和对应函数/行号（写入 docs/server_source_evidence.tsv）；不得复制源码中的个人路径或依赖于存在性不明的类。若服务器持有更新公开版本，先看真实 diff，并说明差异。所有以下改动均属于独立适配方案；不声称上述项目有原生波段 mask、全量无放回采样或 KP3 时序状态实现。

### 2A.2 现有 v0.4.1 代码核查结论（开始修改前实际复核）

- lib/train/data/dataset.py 的 PairDataset、ClipDataset 同时承担 eligible index 枚举、模板/搜索帧选择、原生波段解码、crop、history、增强与输出；现有 clip 选择依托 (sequence_index, last_search_index)，在历史窗口内不放回选择其他搜索帧并排序；具有首帧优先模板概率、可选连续片段。
- lib/train/data/sampler.py 目前主要提供 domain_sampling_weights，不是 CSSTrack 式完整采样器；正式 supervisor 禁止 replacement 的 domain_balanced。trainer DataLoader 使用 shuffle 和完整样本计数。
- lib/data/processing.py 已提供 crop_spec、crop、to_crop、from_crop、history_tensor，以浮点正方形 crop + grid_sample/align_corners=False 实现共享几何。当前没有单独训练 processor，也没有返回空间 padding mask；坐标采用归一化 cxcywh，不是 CSSTrack 标签 xywh。
- PairDataset.make_frame 当前对最近有效过去 GT 的位置/尺度做扰动后裁剪当前搜索帧，这与 CSSTrack 的当前搜索 GT jitter crop 不同。模板每个 search step 重新读取/裁剪；当前模板共享逻辑与 clip 增强基本成立，但存在可验证的重复 I/O。当前可见监督同时受归一化目标几何范围约束，并对标签 clip(0,1)；要实测裁剪边缘、目标中心/尺寸超出范围、无有效空间等情况，不能不分原因截断监督或一律把所有边缘目标当背景。
- lib/train/data/augmentation.py 已有整 clip 的 flip、band_dropout、spectral_gain；需核查不同帧的真实有效波段交集、padding 仍为零、gain 与 bbox/history 变换的对应性。
- lib/data/hsi_reader.py 已支持 manifest 指定的 mosaic、HWC、CHW 及部分数组/图像格式；只有明确配置的波段次序、value_scale/value_offset 和可用波长才允许用。lib/data/manifest.py 已检查标签和帧数一致、finite xywh、有效第一帧；不要绕过这些检查。
- lib/train/actors/dmhst.py 按 B,T 逐帧展开，当前 clip 路径将 batch 各键统一取 v[:,t]，因此不要把字符串、序列 ID、帧号等 debug 元数据不经适配直接加入原 batch 让 actor 崩溃或模型读取 GT。metadata 必须 sidecar 或显式白名单，并经真实 batch 验证。
- lib/test/tracker/dmhst.py 已做到第一帧初始化、上一帧预测裁剪、序列内部连续索引、每序列 reset；保持这一运行逻辑，不因训练改为当前 GT crop 就在测试使用当前或历史真值。

### 2A.3 建议落地的目录职责：参考标准 HST 项目但不复制其接口包袱

在现有路径上增量重构，保持历史入口与 checkpoint 配置的可复现性。下列是拟新增/重构文件，而非声称当前工程已有：

```text
lib/
  data/
    manifest.py                # 序列清单、真实物理 split、标签及对齐
    hsi_reader.py              # 原生高光谱解码、通道与域元数据
    processing.py              # 共享纯几何（crop/坐标/反变换）
    protocol.py                # 官方两划分、索引覆盖与审计
  train/
    data/
      dataset.py               # PairDataset / ClipDataset 装配与索引兼容
      sampler.py               # 可见帧、causal clip 索引与确定性 epoch 覆盖
      processing.py            # 新增 HSITrackingProcessing：训练裁剪/标签/掩膜
      augmentation.py          # 联合空间、合理光谱变换；可选拆 transforms.py
      loader.py                # 可选：统一构造 DataLoader/collate/seed
    actors/
      dmhst.py                 # 保留目标扩散监督和 clip 状态传递
  test/
    tracker/
      dmhst.py                 # 上一预测框裁剪、共享 geometry，不用 train processor
```

先完成职责拆分的旧策略等价测试，再增加 CSSTrack-style 策略。不要为了目录像 CSSTrack 就重复实现 geometry、私自依赖 TensorDict、OpenCV RGB loader 或替换已有模型。建议定义可验证的接口（名字可随实际源码调整）：索引枚举和 frame selection 不负责解码/增强；processor 接受选中的同序列原生 HSI 帧、标注及必要 metadata，返回当前 actor 认可的 z/x/zm/xm/zw/xw/hist/hm/target/visible；公共几何返回 crop spec 供 train/test 一致使用；dataset 负责组装，不新增模型 condition 中的 GT 字段。

### 2A.4 processing.py：高光谱模板—搜索区域处理（主要改动）

1. **训练默认候选策略**：参考 CSSTrack 的当前帧 GT + 随机尺度和中心扰动生成训练搜索区域；对模板使用其自身 GT（默认保留较弱或零模板扰动，具体参数从当前配置与源码核实），搜索 crop 必须有非零训练扰动。对当前搜索 GT 的使用限于训练样本构造、监督标签和可见性判断，不把框、其精确中心、crop offset、全局 frame id、GT 派生偏移、proposal 等作为新增预测条件。不是 Anchor/Reference Box，也不是测试时真值辅助。与旧任务中“当前 GT 不进入条件”的定义兼容：视觉 crop 是监督式训练的数据构造，预测分支无法读取当前框数值。不得用当前 GT 更新时序状态。
2. **保留对照与显式配置**：建议配置 data.search_crop_mode=gt_jitter / past_gt（名称以新增实际代码为准），主候选采用 gt_jitter；完整保留 v0.4.1 的 past_gt 行为与历史 checkpoint 加载。基线 fallback 与兼容加载不得默默改语义。先完成两个模式的真实数据预检和随机目标偏移统计，不因文献就宣称 gt_jitter 性能更好；若两者对比，除 crop 策略外同一模型、数据索引、种子、训练预算。KP0–KP3 核心对照使用同一 crop 策略，不得逐组分别选更优策略。
3. **jitter 规则**：参考源码的正尺寸 log-scale Gaussian 扰动以及以扰动框面积平方根为尺度的二维中心均匀扰动；模板/搜索参数显式区分，且与配置值的实际语义一致。CSSTrack 中的 uniform 因子与本工程旧 Gaussian std 不是相同物理量，不直接沿用相同数字后宣称等价。先记录旧配置和新配置、随机分布/目标中心与尺寸统计、出界率；以当前默认 128 template / 256 search、区域因子 2/4 作为未修改时的基线，核实最终有效 cfg。禁止随意调大搜索范围来掩盖训练/测试差异。新参数预声明后统一控制。
4. **正方形 crop 与边缘处理**：共享 lib/data/processing.py 的浮点归一化几何；根据实际目标面积及 factor 裁剪、padding、空间 resize，仅在空间维操作，不混合光谱通道。若选择 CSSTrack 的整数裁剪/ceil/round 对照，必须 train/test 同一实现并严格验证半像素与 bbox 映射；不得用其 xywh 公式直接替换现有 cxcywh。如果 padding mask 需要输出，使用与图像一致的采样网格，明确 True=padding 或 True=valid 并使用归一化坐标对拍；不要把空间 padding mask 与 spectral mask 或 segmentation mask 混淆。现有模型若未消费 spatial mask，可先用于审计/检查，不能宣称模型已用；若要注入 decoder/backbone，作为单独配置及真实梯度/掩膜消融，不强行更改模型。
5. **监督框与可见性**：原始 GT 的坐标系必须核实（原始马赛克像素 vs 重建 cube 像素、xywh vs xyxy、0/1 起始约定）且只转换一次。全尺寸框和归一化 cxcywh 可逆；部分出界样本不能简单按中心/宽高截断而扭曲 label。明确区分 annotation_valid（有限、正宽高）、target_visible（数据集提供时）、target_in_crop（根据现有响应场可表示范围与几何）、padding_valid、temporal_valid、band_valid。保留原始框供审计；仅对模型不能表示的定位目标依据明确的 loss 支持做 mask 或记录可验证处理，不伪造负例、分割 GT 或重新居中消除困难样本。核对 heatmap/offset/width-height 的支持域及实际 loss，真正超出搜索范围且模型支持的背景监督仍应学到；不可见帧的处理以真实数据 annotation 与现有损失语义为准。
6. **CT/SSM 时间约束**：所有 clip search 独立生成训练 crop，保留相对时间顺序；无需严格连续帧号，也不喂绝对帧号。模型状态只基于已输入视觉帧及已合法条件传播，重复 DDIM 去噪不多推进视频时间。对 legacy trajectory/history 实验，历史只含严格早于当前帧的数据，坐标映射使用当前 crop spec，训练可用历史带噪 GT（明确 teacher-forcing，不能包含当前/未来 GT），测试只可用历史预测。不因换 crop 策略给 KP3 新增历史框条件或 history 可靠性阈值。
7. **I/O 改善**：同一 clip 的固定模板 decode/crop 只做一次并复用（如要做共享 augmentation，使用相同结果且不发生原地别名写污染）；不同 search 读取在同一序列，优先复用已核验的元数据和索引，不无界缓存所有 HOT2023 数据。重复读取模板优化必须做等价性、非原地检查和实际时间/内存统计；与共享 template feature cache 相区别。

### 2A.5 sampler.py：不连续多帧因果采样 + 全量覆盖（严禁照搬随机总量）

1. 使用 manifest train 中全部域和全部序列。构造可审计的 eligible 样本索引表，每个索引是一条确定记录，例如 (sequence_id, last_search_idx)。一轮训练通过 shuffle without replacement 遍历完整索引表、drop_last=False，不能用固定 samples_per_epoch 作为截断、忽略 index 后任意重抽其他序列或 weighted replacement。保留 optional balanced 作为明确非主协议历史消融，不混入正式结果。
2. 默认 1 个模板 + 3 个 search（核实加载后的 KP3 data.clip_len=3；batch size 表示 clip 数）。同一 clip 全部帧来自同一序列、同一目标及同一传感器域；从 visible/valid 候选中随机取 search，允许非连续，**distinct 且严格递增**，满足 z_idx < x_idx1 < x_idx2 < x_idx3。模板采用首帧优先加随机过去可见模板策略（现工程已有 0.7 首帧概率，应保留或显式消融），固定在一个 clip 内，不错配不同 template。若使用 max_gap/clip_span，明确是相对哪个锚定索引、边界是否包含，保持可复现；当前 clip_span=12，连续采样概率以最终 cfg 为准，不随意改值。帧号用于 dataset 内部排序与审计，不是模型位置编码或严格连续训练要求。
3. 在固定末帧 anchor 或预声明窗口内抽取其他较早 search 时使用无放回抽样；若候选不足，使用有明确上限且 deterministic 的窗口扩大策略/短 clip 兼容策略，不能无限 while、随机重复帧填充假时序、更换目标或跨 split 取样。先审计短序列、首帧、缺失标注、不可见段与极端帧间隔。若真实序列不足 3 个有效 search，优先使变长 clip 通过清晰的 temporal_valid mask 处理，必须测试 actor/state/Loss 是否跳过 padding 并避免伪状态更新；不能直接新增 mask 而 actor 仍每帧训练。若无法安全支持，保留真实数据记录，明确不可用位置原因及影响，请用户确认后处理，不静默删除训练序列、合成帧或放宽 GT 要求。原项目 verify_protocol 对没有 eligible clip 的训练序列 fail closed，不能取消这一报警。
4. 全量训练的可操作含义必须分开统计：所有物理 training 序列均列入清单；每轮每个 eligible anchor 恰好访问一次；首帧初始化、短片段边界和无效 annotation 可能不是 eligible search anchor，但可以充当真实 template 或历史（符合条件时）。早期帧被随机选为其他 search，不等于其每轮必然被监督，也不等于枚举全部组合。额外统计每轮每域/序列唯一 search 帧、重复 search 上下文次数、模板数、eligible vs actually seen 索引。若用户要求每个可监督帧每轮至少一遍，必须审计覆盖缺口并使用经验证的变长/边界采样兼容，而不是把现有 eligible anchor 覆盖谎称每个物理帧覆盖。
5. 随机性控制：保留 seed+epoch 训练随机性、DataLoader generator 和 worker_init_fn；为 sampler/processor 提供以 seed、epoch、sample index 派生的显式独立 RNG（实现时核查跨 worker 的 epoch 传播，避免 Python hash 随进程变化），相同配置和 epoch 可重复，不同 epoch 仍多样。断点恢复按同 epoch 重建顺序和 augmentation 参数；严禁引入 worker schedule 依赖而不记录。新增 tests 检验 workers=0/多 worker、不重复 anchor、最后不足 batch、固定 seed、不同 seed、恢复 epoch 采样身份。正式 GPU 数值 bit-level 一致性须实测，不作无条件承诺。
6. domain、seq_id、template_idx、search_indices、sample_index、crop spec、失败原因等建议只存调试 sidecar / 汇总计数，不默认混入 actor 的 tensor 字典或每 batch 巨量写盘。训练每 epoch 落地 coverage 与日志；通过完整索引 set/bitmap 或等价方法验证 unique_seen与len(data) 一致，而不仅是 seen 总数，避免重复计数掩盖遗漏。数据异常明确报错，定位序列/帧，不靠 catch-all 重抽别的样本使训练看似“能跑”。

### 2A.6 transforms / dataset / loader：原生 HSI 三域联合一致性

- 原始 mosaic 先按已有可验证传感器规范重建到 native HSI，再 crop/flip。不能在 mosaic 直接普通随机水平翻转后仍假定原 band order。分别检查 15 Red-NIR、16 VIS、25 NIR 的空间尺寸、实际传感器 layout、波段索引/无效位置、值域，再填充到实际 cfg.max_bands（当前默认 32）；padding mask 与真实 band mask 不得混用。
- 真实波长未知保留 unknown，不虚构 nm 或套用别的域。归一化使用有证据的 radiometric value_scale/offset，必要的统计只在 training 拟合并冻结；真实数据若只有 PNG/mosaic/已重建 cube，保持对应正确 dtype、bit depth 及通道数，不强制 RGB uint8、RGB/BGR/灰度。源代码使用伪彩拼接不代表当前 KP3 应该引入 RGB 分支。不可因对照代码切片而任意删 15/16/25 原生波段。
- 同一 clip 的模板与有序搜索共享随机空间翻转及必要的光谱增益/正则化参数；图像、归一化 bbox、history、padding mask 一起变换，不能只翻转图像或 GT。对 normalized cxcywh 的水平镜像中心对应 1-cx，宽高保持；padding mask 同时翻转。纯 HSI 的 spectral gain/band dropout 以原有配置为基准（核查有效 cfg 中 0.1/0.1/0.5 是否成立），使用共享同波段扰动，保持物理通道顺序、无效/补零通道为 0，真实各帧 mask 变化时不捏造波段；至少有真实有效波段，避免 per-frame 不受控随机 fallback。不要叠加无依据的大幅颜色/光谱变换、Copy-Paste、随机擦除或时间反转，需做研究消融时独立配置。
- Collate 统一布局：现有 pair 输入 B,C,H,W；clip 输入 B,T,C,H,W，模板在 actor 逐帧 API 下可逻辑共享，但输出形状与模型合同兼容。z/x 的 zm/xm、zw/xw 必须与 C 维对齐；目标 target B,T,4、visible B,T、hist/hm 按当前 history 长度，实际字段以源码和真实 batch 为准。时间 padding 若支持须有独立 temporal_valid 且 state 不推进、loss 不统计 pad；不能让 B/T 维交换或因不同传感器导致错位。模板 128 / 搜索 256、max_bands 32、3 search 只是当前配置参考，不硬编码到类；预检输出实际 shape。
- Loader 参考 base_functions 的配置驱动方式，统一 batch_size/worker/pin_memory/seed 与 split；主协议 train 只建训练 loader，**不创建 validation random crop loader**。独立 tracker 逐真实序列在 validation 做 OPE，关闭随机训练增强和 GT-jitter，不使用当前/未来框；首帧合法初始化，之后上一预测 crop；DDIM own seed/状态行为保留。
- 对耗时瓶颈先实测 I/O、decode、crop、增强、collate、GPU 等待的分项时间，再考虑 worker 数量、prefetch、缓存和 pin_memory。不要为提高 FPS 将原生 HSI 提前截成少量伪彩波段或跳过数据。

### 2A.7 新增数据专项验收和可对照实验（必须先通过，再启动真实训练）

下列测试名称为拟新增，请实际编写并运行，不是声称已存在或通过。建议 tests/test_hsi_processing.py、tests/test_causal_sampler.py、tests/test_data_pipeline_hot2023.py，后者需要实际 HOT2023 路径的 server integration test，不能用 synthetic 伪造真实结果。

| 验收项 | 必须验证的实际断言/产物 |
| --- | --- |
| 真实三域读取 | 原始文件和官方/可信重建参考对照，空间坐标和 15/16/25 波段、dtype、值域、band mask、known wavelengths，至少一个真实 batch/域及完整帧解码审计 |
| Crop/坐标闭环 | 中央、边缘、越界、小框、大框、不同传感器尺寸；xywh→crop cxcywh→原坐标误差、flip 双反、像素级对拍、padding mask 一致 |
| 两种训练 crop | 旧 past_gt 的同 seed regression parity；gt_jitter 的真实 bbox/扰动分布、目标覆盖/出界率、template 一致性与没有 GT 作为条件；不得因测试错位自动重试/重居中 |
| 因果时序 | 随机不连续、连续候选、不足、重复搜索帧、短序列、遮挡；严格排序与模板早于搜索；actor 每 clip reset、每合法 search 更新一次 |
| 全量覆盖 | 物理根与 manifest 对账；每轮所有 eligible index 恰访问一次，所有合规序列出现、末批保留；每域/序列计数及不可监督原因 |
| 光谱与联合增强 | 任意 C、补零仍为零、实际波段 mask 正确、共享增益与 flip、bbox/history 不错位；验证模板一次解码无别名副作用 |
| Dataset/Actor 合同 | pair 与 clip 混合域 shape、mask dtype、batch 与 T 维；真实 batch forward/backward & optimizer update、finite loss/gradient；损坏文件异常明示 |
| 避免测试泄漏 | 只改 validation 第 2 帧以后的 GT/visibility，不改第一帧或图像、固定 RNG，在线预测及 crop/state 完全不变，metric 允许变化；对训练 GT 的检查则区分视觉 crop 与模型显式条件，不错误要求 GT-jitter 的 crop 不随监督框变化 |
| 断点及耗时 | 同 seed/epoch 样本选择与增强记录复查；末批训练计数、完整 checkpoint 与逐 epoch OPE 真正运行，记录真实 I/O/crop/GPU 时间，不把诊断速度当正式 FPS |

输出：data_pipeline_source_audit.tsv（或写入现有 evidence 表）、data_index_coverage.json（每域/每序列/每轮）、data_processing_diagnostics.json（实际 crop/坐标/波段/增强数据）、单测/真实预检日志及明确当前采用的 crop 策略。训练启动前以原生 CUDA 实际运行至少每域一个 batch 前反向及至少一个真实 validation 序列 OPE 诊断；只用 validation 做确定性流程/指标核验，不用这些结果调参。完整训练采用全量 manifest；诊断子集必须显式标注且绝不用于正式训练或产出主指标。

主实验优先使用通过上述验收的 CSSTrack-style GT-jitter 数据管线与 KP3 启动正式 HOT2023 训练；保留旧 past_gt 策略作为最小控制变量消融（随后相同固定 epoch、seed、模型、NFE 与其它处理比较）。若改动涉及架构、loss 或引入新模型输入，不纳入 data-only 消融，分别记录。四组基础协同 KP0/KP1/KP2/KP3 统一采用同一已声明数据管线。不得依据同一 validation 单次结果不断修改数据增强或模型并归因于 Diffusion×Mamba。

## 2B. 本轮新增硬任务：参考 CSSTrack 完整 lib/train，规范训练工程而不改变研究变量

本节是在 v0.4.3 的 2A 数据处理要求之上的增量补充，覆盖旧任务中与本节冲突的工程组织建议。先按现有代码建立可运行的基线，再实施训练基础设施的等价重构，随后才启用 2A 的 GT-jitter 等数据语义变化；不得把结构重构、数据语义、模型损失、优化策略、新预训练等混为一次无法归因的改动。本轮仍是独立 Diffusion-Mamba-HST，保留 KT3 原路线和 KP3 候选路线，不依赖 SST-SAMTrack/BiSSTDiffTrack，不另建换壳版 CSSTrack，不因迁移目录而更换 encoder、conditioner、扩散对象、Mamba 状态或目标定位 head。

### 2B.1 全 lib/train 源码证据和迁移边界

本轮已读取 hscv/CSSTrack 固定提交 00cccaa336183fc4a909e106b3000d5954d9e017 下 CSSTrack-HOT2020/lib/train 的真实训练文件，并补查 CSSTrack-IMEC25/lib/train 的入口、装配、loader、trainer。仓库根目录存在 HOT2020 和 IMEC25 工程；未发现 HOT2023 专用目录，不得将其训练配置或读取器伪称 HOT2023 官方实现。下面列出实际源代码观察（源码可直接点击核查），本工程目标设计是独立适配，非原项目已有功能。执行者仍须在服务器核对 commit、行和具体版本，记录 diff；如有不同，以真实代码为准并解释。目录里存在文件不等于该模块被训练调用。

| CSSTrack 固定源码证据 | 实际观察 | 本工程迁移边界 |
| --- | --- | --- |
| [run_training.py L16–104](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/train/run_training.py#L16-L104) | 命令行、随机数种子、settings、配置路径、dispatch train_script，支持蒸馏分支及可选 NCCL。 | 参考薄入口与装配分离；保持 tracking.train 当前 CLI、显式 GPU/manifest/config 参数；不复制固定 GPU 0、基于外部私有环境的路径或无用蒸馏入口。 |
| [train_script.py L112–180](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/train/train_script.py#L112-L180) | 读取 cfg，构造 loader、模型、objective、Actor、optimizer、scheduler、trainer；真实 trainer 接收 [loader_train]，即使 builder 构造了 val loader 也丢弃；特定预训练和冻结逻辑属于 CSSTrack。 | 统一 train_script.run 装配而不是塞进模型；禁止构造内部 val loader；保留本项目所有合法 variant 与显式 prior 权重语义，不复制无依据的预训练路径、strict=False 或冻结。 |
| [base_functions.py L11–98](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/train/base_functions.py#L11-L98) | cfg→settings；名称到数据集；构造 transforms/processing/sampler/loader；该 HOT2020 版本选择首个数据集，val loader 仍构造，loader 使用 drop_last=True、stack_dim=1。 | 采用统一工厂与数据配置；多域实际 manifest 全部启用、drop_last=False、无放回完整遍历、不创建 val loader；B,T 合同不改为 T,B。 |
| [base_functions.py L103–143](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/train/base_functions.py#L103-L143) | AdamW；按名称区分 backbone 学习率组；配置 StepLR/MultiStepLR；含只训练 cls 的选择。 | 当前基线单 AdamW 固定 LR；默认等价保持，不隐式引入 scheduler、backbone multiplier/freeze；需要比较时显式独立 variant、同源配对。核对实际模型参数归属，不只凭名字匹配。 |
| [actors/base_actor.py L4–42](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/train/actors/base_actor.py#L4-L42) / [actors/csstrack.py L20–103](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/train/actors/csstrack.py#L20-L103) | Actor 包装模型与 objective，处理帧/Batch，构造 bbox 与 heatmap 监督，组合 GIoU/L1/focal 等及其光谱分组相关损失，返回 loss/status；存在捕获损失异常置零的行为。 | 采用 Actor 职责划分与返回合同；保留当前扩散监督和 B,T、可见性、状态传播；不得替换成他人组级损失、直接添加辅助损失、异常置零、未保护的分母。 |
| [data/loader.py L76–89](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/train/data/loader.py#L76-L89) / [L127–198](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/train/data/loader.py#L127-L198) | LTRLoader 结合特殊 stack/collation；stack_dim=1 时序维在前，部分实现调用旧 PyTorch storage API。 | 参考集中化 loader；保留本项目标准 DataLoader、B,T、mask 和原生波段、时序轴；不复制旧私有 storage API、TensorDict 或强制 RGB 的 collate。 |
| [dataset/base_video_dataset.py L6–105](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/train/dataset/base_video_dataset.py#L6-L105) / [dataset/hsi3d.py](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/train/dataset/hsi3d.py) | 视频数据集抽象、序列信息与实际取帧；HSI3D 具体序列、标注和高光谱帧解码。 | 将物理序列 adapter 与训练 clip 装配分开；仍复用 lib/data/manifest.py、hsi_reader.py 等唯一数据源，不重复读 GT 或实现 mosaic。 |
| [trainers/base_trainer.py L62–145](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/train/trainers/base_trainer.py#L62-L145) / [L190–223](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/train/trainers/base_trainer.py#L190-L223) | epoch 生命周期、scheduler step、临时文件后重命名；实际保存条件 epoch%10==0；load_state_dict(strict=False)，optimizer.load_state_dict 被注释；fail_safe 路径可能打印 Finished training。 | 仅借鉴生命周期及原子保存；沿用本项目不可覆盖逐 epoch 权重、严格加载并恢复 optimizer/scaler、明确 error exit；不可复制每 10 epoch 保存或吞异常。 |
| [trainers/ltr_trainer.py L66–136](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/train/trainers/ltr_trainer.py#L66-L136) / [L144–199](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/train/trainers/ltr_trainer.py#L144-L199) | mode、Actor、AMP/backward/optimizer、统计与计时，分布式 sampler.set_epoch；所示 AMP 路径与非 AMP 梯度裁剪不完全一致。 | 采用具体循环与通用生命周期分离；保留本工程 AMP unscale→按样本归一化→梯度裁剪→step、尾批与梯度累积，不复制缺失的 AMP clipping。 |
| [admin/environment.py L93–103](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/train/admin/environment.py#L93-L103) / [admin/settings.py](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/train/admin/settings.py) / [admin/stats.py L19–41](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/train/admin/stats.py#L19-L41) | 本机环境 settings、路径装配、AverageMeter 以样本数加权；实际存在 local/multigpu/TensorBoard 等管理文件。 | 仅实现必要环境检查、配置和本地统计，不复制私人路径、不覆盖用户 local.py、不建立第二套 cfg。日志保持本地，TensorBoard 如需可选，严禁未经授权上传 W&B 或外部遥测。 |
| [IMEC25 train_script.py L137–177](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-IMEC25/lib/train/train_script.py#L137-L177) / [base_functions.py L83–101](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-IMEC25/lib/train/base_functions.py#L83-L101) / [base_trainer.py L88–108](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-IMEC25/lib/train/trainers/base_trainer.py#L88-L108) | 对照版本也采用 train_script→LTRTrainer、构造 train/val loader（实际 train-only 装配）、drop_last=True、每 10 epoch 保存。 | 证明工程分层可参考，不构成本项目采样、checkpoint 或验证策略的依据。 |

同时继续按照第 1、2、2A 节核对 DaSSP-Net、HyperTrack、HoTMoE 真实 train 脚本和 Actor/trainer 的对应职责；没有可读源码的部分标 unavailable，不为凑齐目录虚构函数或调用。HOT2023 的三域格式以实际文件和第 2A 节证据为准。Diffusion/Mamba 部分仍按各自源代码审计，训练基础设施不能改变扩散时间步或 SSM 语义。

### 2B.2 当前基线真实结构与目标目录

当前本地 v0.4.1 代码实际已有 lib/train/actors/{base_actor.py,dmhst.py}、lib/train/data/{augmentation.py,dataset.py,sampler.py}、lib/train/trainers/trainer.py、lib/train/fit_codec.py；tracking/train.py 调用 trainer 中的 run/parser。当前 trainer.py 的 run 同时处理配置合并、协议、模型、数据、优化器/AMP、checkpoint、epoch loop、统计。当前没有完整 CSSTrack 式 admin、base_functions、train_script、独立 BaseTrainer 等。执行者需先复查当前 checkout（服务器可能已完成部分改动）；不要先建空文件、重写现有类或重复实现，以下是拟迁移职责而不是既成目录。

建议目标结构（文件名/类名可据真实工程合理微调；共同模块不要搬成重复实现）：

```text
Diffusion-Mamba-HST/
  configs/                         # 保留所有既有配置与 variant
  lib/
    config/                        # 现有唯一 cfg 解析/合并
    models/                        # 现有独立 Diffusion + Mamba 模型
    data/                          # 保留跨 train/test 唯一物理数据和几何
      manifest.py
      protocol.py
      hsi_reader.py
      processing.py
    train/
      __init__.py
      run_training.py              # 薄 CLI orchestration
      train_script.py              # 根据 resolved cfg 装配训练组件
      base_functions.py            # dataset/processor/loader/optimizer 工厂
      fit_codec.py                 # 保持现有 train-only latent codec 拟合
      actors/
        __init__.py
        base_actor.py
        dmhst.py                   # DMHSTActor；保留 pair/clip 数值合同
      admin/
        __init__.py
        environment.py             # 实际路径/设备/依赖检查；复用 runtime
        settings.py                # 轻量运行设置；引用 resolved cfg
        stats.py                   # 样本权重统计、训练诊断
      dataset/
        __init__.py
        hot2023.py                 # 可选独立序列 adapter；不复制 reader
      data/
        __init__.py
        dataset.py                 # pair/clip 组装；兼容当前导入
        sampler.py                 # 第 2A 节因果采样与覆盖式索引
        processing.py              # 第 2A 节训练裁剪及标签/掩膜
        augmentation.py            # 第 2A 节原生光谱与 clip 联合增强
        loader.py                  # 统一 DataLoader 与 tensor batch 合同
      trainers/
        __init__.py
        base_trainer.py            # 生命周期、状态保存/恢复、严格失败处理
        tracker_trainer.py         # 具体 train_one_epoch 循环
        trainer.py                 # 旧 run/parser 导入兼容；不保留第二套循环
    test/                          # 维持原 tracker/evaluation 实现与 CLI
    utils/                         # 复用现有 runtime、原子写入等公共函数
  tracking/
    train.py                       # 原对外入口，保持所有 CLI 和 module 方式
    test.py
  scripts/                         # 保留 train_and_watch、独立 watcher、矩阵、profile
  tests/
  docs/
```

原则：
- 只在真实职责需要时创建文件。若 dataset adapter 与现有 manifest/reader 调用无法带来独立职责，允许保留 lib/train/data/dataset.py 并解释。data_specs 只有真实清单元数据需要时才添加，不复用 RGB split lists、LMDB、RGB-only datasets、不增加第二份 HOT 清单。transforms.py/processing_utils.py 只有明确公共需求才拆分；默认复用 augmentation.py 和 lib/data/processing.py。
- 不引入空壳、无用接口、未调用的模块、冗长继承链。保持公开函数以及 import 兼容，不复制已有 run/训练循环；做 dependency DAG 防止循环导入。trainers/trainer.py 作为兼容层只 re-export 或转发，不能与 tracking.train 并行持有不同 CLI 语义。
- 固定调用链： tracking.train（原 CLI） → lib.train.run_training（CLI + 实际环境/设备/配置核对） → train_script（唯一组件装配） → base_functions（数据/优化器工厂） + make_model + Actor → BaseTrainer/TrackerTrainer → 原子 checkpoint；独立 watcher → tracking.test → 现有在线 tracker 和 evaluation。禁止训练脚本调用 evaluator 得分或利用得分控制训练。
- 训练内部数据链：真实 HOT2023 training manifest → 序列 adapter（若需要）/lib.data.reader → eligible sampler → pair/clip dataset → HSITrackingProcessing + joint augmentation → train loader → Actor → lib.models → loss/status → Trainer backward/update。概念顺序中的采样应在实际取帧前决定真实有效帧，不能为了套目录而将全序列预先解码到内存。输出 batch 合同见 2A；监督不作为 inference condition。

### 2B.3 配置、环境及实际组件装配

- run_training.py 只负责 argument parser、设备/实际环境、seed/CLI override、调用 train_script.run；复用已存在 parser 选项及脚本兼容。保持 --manifest、--config、--variant、--out、--device、--backend、--seed、--epochs、--batch-size、--workers、--save-every、--codec、--prior-weights、--resume、--cpu-threads、--max-batches 原来的行为，其他 existing flags 也须按实际代码核查保持。不要把用户的运行路径改成另一个外部工程。
- train_script.py 仅负责装配，经协议校验的 loader、实际 make_model、DMHSTActor、optimizer/scaler/可选 scheduler、trainer。模型必须移动到指定 device 后按当前实际流程构造 optimizer，严格加载 checkpoint；不能默认插入新预训练、冻结或用 strict=False 跳过差异。列出实际 shape 和参数数。
- admin/environment 检查 SSTtrack_newenv 的 sys.executable、project 路径、输出目录、CUDA/native 能力、真实 manifest SHA 和读写权限，调用现有 lib.utils.runtime，不写入未经确认的个人路径/CUDA 号。settings 是 resolved cfg 与运行上下文的引用，不写第二套默认配置或覆盖显式 CLI。
- 读取 lib/config 实际 merge 顺序并做回归：基线/增强公共配置/用户 YAML/variant/CLI 等实际优先级（以当前代码为准），不要因重构无声改变合并结果。保存最终 resolved config、参数来源、文件 hash、variant、代码 commit/diff、环境和训练身份。记录既有 cfg 字段的显式默认/兼容迁移；验证 DATA_CFG 的 GT-jitter 确实生效。训练/测试共享几何与模型配置，测试独立载入 checkpoint 的配置，不使用训练增强。
- base_functions 建议提供实际命名可变的 build_train_dataset、build_train_loader、build_optimizer_scheduler，调用 2A 的实现；无 train 内 val loader、无自动验证或 early stop；正式 run 禁止 max_batches 截断和 replacement sampling。loader 只能使用一次合格索引全集，不丢尾批。确定性 seed 规则保持，或任何调整必须明确做同 seed parity/新策略控制。
- 当前 v0.4.1 optimizer 为统一 AdamW，无 scheduler，AMP scaler 依 device 与 cfg；结构重构默认保持 LR、weight decay、grad_accum、grad_clip、batch、学率常量与冻结状态。可选 scheduler/分组 LR 只在具备证据并明确单独配置实验时增加，未启用等价于原训练；不通过 validation 调度。打印逐组 LR、WD、trainable/frozen 参数数量和实际 parameter 归属，断言每个 requires_grad 参数恰好进入一组，不漏、不重复、不把 frozen 参数加入 optimizer。新配置若改变 optimizer 参数组/调度或数据语义，不允许静默 resume 旧实验。

### 2B.4 Dataset / Loader / Actor 合同（与 2A 配套，保持模型行为）

- 物理域、序列名、frame_id、valid/visible、读取信息由已有 manifest 及 reader adapter 唯一确定。clip sampler 不得含训练后的预测裁剪逻辑或自动复制未来标注；processor 只使用当前策略允许的 crop label 和监督。训练/测试几何双向对拍。
- DataLoader 标准输出按当前 Actor 的 B,T（模板/搜索及 mask 实际 shape 由现有代码逐项审计）；不采用 CSSTrack 的 T,B stack_dim=1。显式 tensor/mask dtype 合同和 time-axis 白名单：对每帧张量才执行 [:,t]，clip 常量按其真实 shape 传入，metadata sidecar 仅用于日志；防止字符串 to_device、误切波长和 GT、把未来信息泄漏进模型。默认保留原生不同域的有效波段 mask、padding 与 collate 逻辑。
- Actor 负责模型输入组装、clip causal forward、训练目标构造、损失组合，返回可 backward 的标量 loss 和 detached status；trainer 不重新计算模型损失，model 不直接读取额外标注/debug metadata。可抽分 forward_clip/compute_losses 等真实职责，先与旧 dmhst.py 基线比对。保留 KP3 五通道局部 response x0（实际已实现者）、扩散 timestep/noise/condition/损失权重；所有候选 direct/diffusion 及 Mamba/non-Mamba 的共享条件和原监督保持。避免增加未经支持的 CG、proposal、anchor 或 reliability loss。
- 训练 clip 起始 reset，一模板 + 三按时间先后选取的非连续搜索帧，状态沿合法帧传播且训练梯度策略与旧模型一致；必要时记录每步实际 state 更新，但不引入绝对帧号或未来帧条件。DDIM steps 是同一帧内部去噪，不是三帧时序，不能多次提交视频状态。推理按上一预测中心连续裁剪，仅首帧用真值初始化。
- loss 中分母按有效样本与监督掩膜处理，检查 finite loss/gradient；任何异常保存具体域、序列、帧、实际 batch key/shape、异常 traceback（不暴露私有数据至外部）；不得用 broad except 返回 0 损失掩盖梯度断裂；不因 refactor 默改 loss 权重、target/clipping 或有效样本定义。确需正确性修复时单独测试并记录前后差异。

### 2B.5 BaseTrainer / TrackerTrainer：保留更严格的训练循环及逐轮恢复

- BaseTrainer 管理 epoch 生命周期、种子、恢复域检查、发布 checkpoint 和状态；TrackerTrainer 专注 train_one_epoch、actor.train、forward/backward/AMP 和统计，**不建 val loader、不调用 evaluator**。原 trainer.py 是唯一兼容路由；训练器的更新次数和数据消费以实际执行为准。
- 维持当前样本加权梯度累积：每个 micro-batch 的标量 mean loss 乘实际 clip 数 n，再 scaler.scale(...).backward；累计 flush 时先 unscale，再按本次累计实际 clip 数归一化梯度，再 grad clipping（error_if_nonfinite 或等效明确错误处理），再 scaler.step/update/zero_grad；末尾未满 grad_accum 也 flush。统计真实 optimizer step、micro-batch、clip、search frames、valid frames；若 AMP 跳步则不可计作成功更新。不得用简单 loss/固定累积步数让短尾批权重不等价，不能为复制 CSSTrack 而省略 AMP clipping。
- 现有 epoch seed、DataLoader generator/worker_init 和 sampler 覆盖规则保持；每一合格训练索引访问一次且所有合规序列出现，真实域与序列计数对账，不把多个重复帧/clip 内多个监督混称独立样本。日志至少保存 epoch、真实 seed/cfg、loss 各实际成分、有限性、加权分母、samples/frames、visible_fraction、LR、step、耗时、显存，以及现有组质量/专家诊断（只对真实启用模型）。本地 train.jsonl、run.json 和 supervisor 日志保持；可选本地 TensorBoard 不成为依赖或第二份成功状态。训练耗时/诊断 FPS 与正式在线 OPE FPS 区分。
- 不强制复制 DDP、SyncBN 或 distillation 结构。本轮优先单 GPU 训练 + 独立评估进程；两块卡分别训练与测试并不等同 DDP。未来若实际需求启用 DDP，单独验证 world size、global batch、rank sampler、全量无重复无丢失覆盖与不等步同步、全局加权统计、rank0 原子写、单 watcher，并与单卡对拍；不要直接复制 DistributedSampler 的默认 padding/drop_last 后宣称全量 exact coverage。
- 当前 checkpoint schema 实际含 model、codec、optimizer、scaler、epoch、seed、config、manifest_sha256、variant、debug_max_batches、synthetic_train、prior_sha256。保持其与现有 tracking.test/watch/supervisor 的合同；使用严格 model.load_state_dict、真实 optimizer.load_state_dict、scaler.load_state_dict。默认保持现有 deterministic epoch reseed；若增加 scheduler（仅显式启用）、global_step、RNG 等状态，记录 schema/兼容版本，真正保存及恢复而非伪造计数/随机状态；仅保存与 weights_only=True 安全加载兼容的原生值、张量等，避免 pickle settings/任意对象。不轻易切换旧 checkpoint 的加载安全设置。
- 正式 checkpoint 每 epoch 且仅一次保存为最终不可覆盖的 epoch_NNN.pt；只有完整、可加载 checkpoint 才原子发布，last.pt 不监听；仍保留原 watcher identity 校验。旧 checkpoint 只有在配置、数据策略、模型/优化器结构等保持等价时才允许恢复。改变 crop 策略或 optimizer 分组要新 run 或明确受控迁移，不冒充连续训练。resume 从已完成 immutable epoch，保留日志、验证计数、避免重复 epoch/覆盖；保持允许计划延长 epochs 的原行为并验证配置兼容。不复制原 CSSTrack 每 10 epoch 保存的条件、不忽略 optimizer 恢复。
- 不吞异常、虚报 Finished 或仅打印 traceback 后退出 0。任何数据、shape、finite、checkpoint inconsistency、CUDA OOM、watcher 测试失败必须沿异常返回真实失败，由现有 supervisor/status 处理；保留 partial 日志，不无限 fail_safe 重启。若评估较慢，训练仍应正常推进，独立 watcher 顺序消费所有已发布 epoch。validation 结果不回流训练权重、scheduler、early stopping。独立评估只用 validation，不能因为仿照 CSSTrack 再建第三个 split。

### 2B.6 依次实施、可执行代码验收与明确完成标准

**阶段 A：只做工程职责重构，旧策略完全不变。** 在真实 v0.4.1/服务器当前代码上保存 baseline config、固定数据/种子下的前向 loss/预测/state、每个 batch 的索引、optimizer step 的参数及 grad、短训练日志和 resume 流程。实现薄入口、工厂、settings、trainer 拆分、actor 合同、loader，保持旧 past_gt（或者当前 checkout 实际使用并有记录的旧策略）和同一基线。先跑最小确定性 CPU/reference 端到端回归：相同输入/权重/seed，旧→新采样、张量、loss 组成、反向、单更新、短 epoch、保存与恢复一致（逐张量断言，明确 dtype/容差和随机算子）；GPU/native 实际对拍记录容差及非确定性。旧版基线有已知 correctness bug 时，先把失败复现单独存档，再在明确的修复 diff 中验证，不能把修复称 bitwise parity。不要仅测 import 或自造全零输入。

**阶段 B：落实第 2A 节的 CSSTrack-style 数据增强及完整覆盖。** 完成新 sampler/processing/loader/真实三域 adapter 实检，显式新 cfg 启用 GT-jitter，保留 past_gt 对照；执行其所有几何、因果、光谱、mask、泄漏、全覆盖检查。统一 KP0–KP3 一套数据策略及 optimizer 语义，主实验只更改既定研究变量。不得因组织调整改变任何扩散/SSM 精度政策、默认损失或训练模型容量。纯组织重构无需声称提点。

**阶段 C：验证后按第 3–7 节直接开始真实服务器训练及独立逐轮评估。** 先在 SSTtrack_newenv 实际执行全测试/真实数据审计/真实各域 native 前反向与 online tracking smoke，再以正式配置启动 KP3。继续运行已授权 train+watch，不停留在“代码已优化、建议启动”的文字状态；无 GPU/数据/依赖或未通过检查时，明确阻塞，不伪造执行。

新增或更新以下验收（建议测试文件名，检查实际仓库已有等效用例，禁止重复空文件）：

| 检查 | 必须验证和输出 |
| --- | --- |
| 入口与配置兼容 | tracking.train、既有 wrapper、--help、同一 CLI/YAML 最终配置及优先级、原 matrix/watcher 命令兼容；新 import 无循环 |
| 工厂与数据隔离 | 只构建 training loader，manifest split 和三域记录、原生 band mask、drop_last False、每 eligible index 一次、metadata sidecar；无 validation loader/替代验证划分 |
| Actor 与训练状态 | pair/clip 真实合同、每帧状态、loss/gradient/更新与旧结构 parity；无新增 GT/未来信息，有限性及独立 reset |
| 梯度累积与尾批 | 不同 batch 切分下的同样本加权、AMP unscale 后裁剪、末尾 flush、累积/实际 optimizer step 统计和非有限失败测试 |
| 优化器工厂 | 默认 AdamW 参数及配置完全一致、所有 trainable 参数唯一归属；仅若新增 scheduler，检查 schedule 的实际每轮值、真实 state 恢复和固定配置对照 |
| 严格保存与恢复 | CPU 确定性对比 uninterrupted 2 epoch vs epoch1→resume epoch2（模型、optimizer、scaler、样本顺序、step，忽略时间等非确定元数据）；服务器 GPU 记录合理容差，真实 checkpoint 读取；相同文件不得覆写 |
| 独立 watcher | 2 epoch 小规模完整的 train+watch 回归；两个 immutable checkpoint 对应两个 validation 结果及完整 identity；故障/重启/补评/并行延迟/不重复；验证训练器没有 evaluation 回调 |
| 训练统计与异常 | sample/clip/frame 分母、loss 项、params、LR、峰值显存、耗时准确；模拟失败不写成功标记；旧 checkpoint/配置不兼容必须报错 |
| 真实环境预检 | 三域真实 HOT2023 每域实际 batch forward/backward/update，batch/AMP/native 配置和有效波段，至少一个 validation 真实 OPE 序列，以及第 2A 和第 4 节全部约束 |

交付 docs/TRAIN_FRAMEWORK_SOURCE_AUDIT.md（固定源码证据、真实现存代码与拟改/完成状态）、docs/TRAIN_FRAMEWORK_CALLGRAPH.md（训练/推理调用链、实际类/函数、目录树）、docs/TRAIN_REFACTOR_PARITY.md（旧/新对拍数据及日志位置）、更新 server_source_evidence.tsv（真实 diff 与测试证据）、真实 resolved cfg、实际 tests 和运行日志。文档中所有文件和函数均应从最终真实工程生成或核实；不要将上述建议类名直接当作已存在的 API。最终报告区分已完成的工程重构、数据策略改变、未执行的可选功能、实测效果和运行状态；没有真实训练结果时，不声称提升指标。

## 3. 服务器环境与完整数据协议（必须实施）

### 3.1 固定复用 SSTtrack_newenv，按需安装，不另建正式训练环境

用户明确授权在 **SSTtrack_newenv** 中安装本项目缺失依赖并开展训练和测试。普通缺失包和可无冲突补装的扩展可以直接安装，无需为每个包另行等待确认；但不要使用 sudo、不要改系统 CUDA/驱动，不要卸载他人所需依赖，不要无差别升级 Python/PyTorch/CUDA/NumPy 及整个环境。优先复用已经可用的依赖，对核心版本替换可能破坏其他 HST 项目时，先保存环境快照、评估冲突及回滚方法；如无法非破坏性安装，则给出具体证据与必要的变更方案，请用户确认，不自行切到另一个环境开展正式实验。

在项目实际根目录运行并核验：
```bash
pwd
git status --short                 # 若不是 Git 工作树，记录实际情况
conda env list
conda activate SSTtrack_newenv
# 非交互式 shell 无法 activate 时，用 conda run -n SSTtrack_newenv
# 或通过实际 conda base 路径加载 conda.sh 后 activate；不能落回 base/system Python
which python
python -V
python -m pip --version
python -c 'import os,sys; print("env", os.environ.get("CONDA_DEFAULT_ENV")); print("prefix",sys.prefix); print("exe",sys.executable)'
nvidia-smi
nvidia-smi -L
command -v nvcc && nvcc --version
df -h .
```

检查运行的解释器真正位于该环境。记录实际环境路径、Python/PyTorch 版本、PyTorch CUDA runtime、显卡驱动、设备 compute capability、CUDA_VISIBLE_DEVICES、可用显存、磁盘与编译工具。若已安排训练设备，核验可见逻辑 GPU 编号与物理编号的映射。缺 nvcc 不自动意味着已有 CUDA wheel 无法运行；若要本地编译扩展，再检查实际构建所需编译器/toolkit。不得猜测版本。

安装前建立本地实验目录环境快照（不得记录或外传含 token/私有地址的敏感信息，必要时脱敏）：
```bash
mkdir -p runs/env_audit_v044
conda list > runs/env_audit_v044/conda_before.txt
python -m pip list --format=freeze > runs/env_audit_v044/pip_before.txt
python -m pip check > runs/env_audit_v044/pip_check_before.txt 2>&1
```

按实际源码、`requirements.txt`、`pyproject.toml`、import 和版本检查生成依赖缺失清单。这一版明确声明 Python >=3.10、torch >=2.4，普通依赖为 numpy>=1.24、PyYAML>=6、Pillow>=10、scipy>=1.10、tifffile>=2023.7；native Mamba 路径还有真实的 mamba_ssm 及其 CUDA 扩展依赖（causal_conv1d 是否需要及兼容版本按实际安装版本核实）。这些是当前工程约束，不是科研服务器已经满足的事实。现有 SSTtrack_newenv 如为 Python 3.9、旧 torch 或其他组合，不得未经测试直接更改 pyproject 版本声明，也不得谎称兼容；先核查语法/API（例如 torch.amp.GradScaler）、依赖和真实 GPU 路径，优先做有证据、无语义变更的兼容补丁及回归测试。若确实必须升级核心运行时且会影响既有项目，明确报告冲突和最小升级/回滚方案，待确认后仍在规定环境执行。

普通依赖检测（发行包名和 import 名不同；不能把 import 失败都当作没有安装）：
```bash
python - <<'CHECK_DEPS'
import importlib
import importlib.metadata as md
import sys
print(sys.executable, sys.version)
for mod,dist in [('torch','torch'),('numpy','numpy'),('yaml','PyYAML'),
                 ('PIL','Pillow'),('scipy','scipy'),('tifffile','tifffile'),
                 ('mamba_ssm','mamba-ssm'),('causal_conv1d','causal-conv1d')]:
    try:
        obj=importlib.import_module(mod)
        print(mod, 'IMPORT_OK', md.version(dist), getattr(obj,'__file__',''))
    except Exception as exc:
        print(mod, 'CHECK_NEEDED', type(exc).__name__, str(exc))
CHECK_DEPS
```

补装流程：
1. 已安装且通过版本/功能校验的包不动；逐个定位 ModuleNotFoundError（缺包）、ImportError/undefined symbol（ABI 或扩展不兼容）、版本约束不满足等真实原因。
2. 在同一解释器内使用 `python -m pip install <已核实的缺失包及兼容版本>` 或 `conda install -n SSTtrack_newenv <已核实的兼容包>`（替换占位符后再执行）；先判断已有版本依赖，必要时查看 dry-run/solver 计划，不能因一次 import 问题就整套重装。不要不加检查直接 `pip install -U -r requirements.txt`；不能让 pip 自动把已正常工作的 GPU torch 换成 CPU wheel。源码若采用 editable 安装，需要先确认元数据与所有依赖匹配，再选择 `python -m pip install -e . --no-deps`，而非无条件触发重装；项目也可从根目录通过 `python -m` 运行。
3. 对 mamba-ssm/causal-conv1d：根据实际 Python、torch、torch.version.cuda、ABI、GPU、官方源码及对应发布说明选择可信兼容的 wheel 或官方源代码构建。不得随意编造固定版本、wheel URL 或直接安装未核验的第三方二进制。若编译需要 ninja、packaging、setuptools 等，按实际错误补装；`--no-build-isolation` 仅在对应官方构建说明且现有构建依赖确认后使用。保留安装命令、来源、版本、退出码、失败日志。
4. 安装后重新运行上述 import 检查，`python -m pip check`，对比安装前后包版本和冲突；不得为“pip check 无误”强行改动无关历史包。现有项目相关依赖出现新冲突必须修复并回归，历史无关冲突据实列出。
5. 必须执行官方 native Mamba 的真实 CUDA forward、backward 和本项目 KP3 实际 native 路径测试；不能只证明 import 成功。用项目实际 Mamba 构造/参数验证 selective scan 调用、梯度有限及参数可更新。torch.cuda.is_available() 为真但 native kernel 初始化/执行失败时先修复实际原因；正式 KP3 禁止偷偷改为 `reference`、CPU 或假 CUDA。若真的无法取得依赖、网络/编译权限不足、GPU 不可用，则明确列出实际阻塞，不伪造训练已经开始。
6. 将整理后的项目运行所需依赖及实测兼容版本写入服务器本地环境记录/锁定清单（不宣称任意服务器通用）。保存 conda_after.txt、pip_after.txt、pip_check_after.txt、安装与 native GPU smoke 日志。所有训练、watcher、后续单独测试、profile 均使用同一个环境解释器；核实子进程通过 sys.executable 调度。环境未变更时也要保留检查记录。

### 3.2 唯一数据集 HOT2023：training 整体训练，validation 整体测试

查找并核实服务器上的真实 HOT2023 根目录；优先读取当前项目已有本地路径配置、数据说明及已有公开 HST 项目适配代码，必要时仅在用户授权科研数据目录进行查找，不递归扫描整个系统或其他用户数据，不臆造路径。三域统一训练和测试：15 Red-NIR、16 VIS、25 NIR 是需要核查的目标域，实际目录、通道顺序、帧数、域名与存储格式以服务器文件和真实 dataset 程序为准，不凭域名称硬编码。兼容根目录下 training/validation 再分域，或每域目录下各自 training/validation 的实际组织。不得将 HOT2020、HOT2024、IMEC 等混入 HOT2023 主实验，不自动选择其他数据。

| 物理目录 | manifest 内部 split | 用途 |
| --- | --- | --- |
| HOT2023 的所有 training 根及域 | train | 全量训练，包括全部合规序列和可用于监督的索引 |
| HOT2023 的所有 validation 根及域 | validation | 全量逐帧 OPE 测试，每个 epoch 使用同一清单 |
| 独立 dev/val/test 或随机划分 | 禁止用于本轮 | 不创建，不搜索额外测试集 |

内部 split 的 train 是用户物理目录 training 的映射；validation 仍为 validation。检查实际配置加载后的 train.train_split=train，正式评估显式 --split validation。历史实验基线中若存在 eval.split=dev（旧兼容默认）、legacy train/dev/test 或选优脚本，应核查实际调用并仅为 HOT2023 正式协议显式覆盖/最小修正；不要破坏历史实验，也不要只修改 YAML 而不核查实际评估调用。正式 supervisor 的 watcher 本来显式用 validation，仍须验证其实际运行。

逐域列出 training 与 validation 的实际物理根、序列/目标数、帧数、有效标签、GT 文件名及编码、波段格式、像素坐标、缺失帧。根据真实源码核验数据读取（原始马赛克/重建后的多波段张量、CHW/HWC、不同 dtype/bit depth、GT 扩展名与 xywh/xyxy 等）；不截断波段，不无依据强行统一 8-bit 或修改归一化。对所有实际 training 序列和可用监督样本建立 manifest，所有 validation 序列进入独立 OPE，禁止抽取 dev，禁止只用部分域或静默排除异常。禁止用 validation 拟合归一化、先验或 codec，禁止使用测试后续帧真值作为搜索中心/目标更新。仅初始化帧、缺失/无效目标、clip 历史长度等任务定义造成的不可用搜索位置须量化；训练 uniform sampler 不放回，每轮遍历所有 eligible clip/pair 索引（并非保证每轮抽中所有可能的时序组合），drop_last 不得静默丢弃末批训练样本；实际各轮记录数据/迭代/样本数，核实目录中的每个真实训练序列均有被使用机会。域均衡 replacement 不是本轮全量主协议的一部分。validation 每序列独立初始化（第一帧 GT），后续连续逐帧以上一预测中心进行裁剪，不能每隔若干帧重置真值。

使用 configs/hot_training_validation.example.yaml 作为**结构示例**建立服务器实际配置，不能照抄占位路径、波段顺序、GT 或 value_scale。若域内各自 training/validation，配置 split_roots 列举每一个真实根。程序会对已发现 GT 文件名递归检查目录覆盖；此外人工/脚本枚举全部标注及帧的实际命名，检查未知类型、嵌套布局、同一录制/不同目标、帧列表与点位单位。不能只依赖同名文件检查。
```bash
python -m scripts.build_manifest --layout /实际路径/hot2023_verified_layout.yaml --out /实际路径/hot2023_manifest.json
python -m scripts.audit_manifest /实际路径/hot2023_manifest.json --hash --decode --decoded-hash --max-bands 32
```
跨 split 原始 path、内容、解码重复或同源 group 警告须逐项查证；相同帧不同目标不是自动等价于同一任务泄漏，但须记录并请用户确认如何处理。当前程序对未解决交叉碰撞 fail closed；不得私自删除 training/validation 样本、改 split 或隐藏警告。若确认有官方合法重复，需要另行实现经过用户确认的精确例外审计，并保留原始清单；禁止宽泛忽略重复。检查完整解码、数据一致性、所有域样本、每训练序列至少一个可用样本。保存 coverage.json、audit.log 与数据清单摘要（不提交原始 HSI 数据）。

## 4. 在同一环境完成预检，排除问题后直接开始正式训练

安装依赖和修复完成后，确保 `SSTtrack_newenv` 已激活、工作目录为本项目根。下列只是最小验收流程，若既有输出目录存在，创建新的诊断目录，不覆盖历史结果。旧版 47/47 单测和 CPU synthetic 结果只能作前次记录，不代表服务器本次运行成功。先实际运行：
```bash
python -m unittest discover -s tests -v
python -m scripts.make_toy --official --out /tmp/dmhst_toy_v044
python -m scripts.train_and_watch --manifest /tmp/dmhst_toy_v044/manifest.json --config configs/smoke.yaml --variant KP3 --out /tmp/dmhst_synthetic_check_v044 --train-device cpu --eval-device cpu --epochs 2 --batch-size 2 --workers 0 --nfe 2 --backend reference --synthetic --poll-seconds 0.2
```
CPU synthetic 只验证最小流程，不属于 HOT2023 训练，也不允许出现在正式指标表中。预检错误优先根据 traceback、源码、配置及依赖实测修复并重跑；不要无限重试或绕过断言。真实 GPU：对每种实际传感器/域执行真实 batch forward/backward/optimizer step、在线至少连续两帧，核查参与训练参数、finite loss/gradient/pred、状态、显存。预检至少以最终选定 batch/AMP/native 配置运行；本工程 supervisor 自动审计并预检两个设备，但预检默认首 batch，并不代替各域覆盖；可在临时清单或按域构造 minibatch 单独检查（不能用于正式训练、更不能改官方 split）。检查真实 batch 16 是否可行；原 KT/KP 默认 physical batch=4、grad_accum=4（effective 16 clips，3 search frames/clip）；若要 physical batch 16，实测显存并相应明确 grad_accum，双方同配置。不可把 effective batch 当成实际 physical batch，不能暗改模型维度。并发必须留足显存与磁盘（所有完整 checkpoint 与评估结果逐轮保留）。先运行若干实际完整数据诊断 step 而非只 fake tensor，训练无 NaN、可保存且可恢复、OPE 无出错；保存真实日志。

核验官方 OPE 指标：本工程当前 AUC=21 个 IoU strict > 阈值的均值，DP20=中心误差 <=20 像素，主指标 sequence mean，另报 frame weighted；默认排除初始化帧、缺失目标不计分。须实际读取对应 HOT 官方评估代码/已有公开实现对拍相同预测，明确差异；未核实严禁写“官方完全一致”。若存在官方不同定义，新增明确命名的官方兼容指标并回归测试，不能无记录替换原有指标。

## 5. 验收后必须真正启动正式训练与独立逐轮评估

**用户已经授权正式训练与测试，不需要在正常安装和预检成功之后再次询问是否启动。新增 data pipeline 专项验收（2A）与完整训练框架重构/等价验收（2B）同样属于硬门槛。** 在实际 GPU、环境、数据、模型、指标口径全部满足要求后直接执行。先以当前候选 KP3 进行真实 HOT2023 正式训练和独立逐 epoch 测试。以下是启动模板，变量值由**实际服务器检查**决定；30 epochs、seed 0、NFE 4 是预声明起始配置，batch 4 grad_accum 4 是基线实际配置。如用户已指定其他 epochs/设备则遵照并记录。先确认不存在同名运行和足够空间；不要复制粘贴占位符直接跑。

```bash
conda activate SSTtrack_newenv
MANIFEST=/actual/server/hot2023_manifest.json
# 先在项目里实际创建并通过预检的 gt_jitter 数据管线 YAML；此路径为占位符。
DATA_CFG=/actual/server/hot2023_gt_jitter_verified.yaml
RUN=runs/hot2023_KP3_seed0_v044
TRAIN_GPU=cuda:0
EVAL_GPU=cuda:1
mkdir -p "$RUN"
# 使用已经确认属于 SSTtrack_newenv 的解释器，子进程继承环境。
PYTHON_BIN="$(command -v python)"
nohup "$PYTHON_BIN" -u -m scripts.train_and_watch \
  --manifest "$MANIFEST" --config "$DATA_CFG" --variant KP3 --out "$RUN" \
  --epochs 30 --batch-size 4 --workers 4 --seed 0 --nfe 4 \
  --backend native --train-device "$TRAIN_GPU" --eval-device "$EVAL_GPU" \
  > "$RUN/supervisor.log" 2>&1 &
echo $! > "$RUN/supervisor.pid"
```

训练和测试必须使用实际 HOT2023 manifest。新数据管线配置要通过 --config 显式传入，并核实最终合并配置、真实生效的 search_crop_mode 和 coverage；旧 checkpoint 默认保持旧数据处理策略，不能把旧 run 无提示恢复为新策略。正式训练开始前确认新 config 的 path 存在且已被应用。不得携带 --synthetic 或 configs/smoke.yaml。KP3 正式训练用 native CUDA；完整权重保存频率每 epoch 一次。若同一块 GPU 仅能容纳训练而不能容纳并发测试，不要假装两个进程都正常运行或擅自降低模型规模；核实是否可安排另卡/调度资源，必要时明确阻塞。用户若只给一张卡，可在实际显存余量允许前提下通过 --allow-same-device 运行独立进程，避免同时运行多个模型矩阵。

用实际进程状态、processes.json、train.log、watch.log、nvidia-smi 核查启动状态。仅启动 supervisor（仍在 preflight）不等同实际训练 PID；必须等预检正常、确认 child 真实运行及首个训练 step/epoch 日志，提供实际 PID/日志。若单卡经并发显存核验后可行，显式 --allow-same-device；否则报告资源阻塞并等待空闲卡，不偷偷改用低精度参考后端。实际资源与原来不一致时如实说明。训练无须等待评估完成再进入下一轮；独立 watcher 顺序处理已保存 epoch，慢评估会排队，训练结束继续等剩余评估完成。

状态机制：
- trainer save_every=1，保存完整 optimizer/scaler/model 等到临时文件，原子重命名 epoch_001.pt 等，绝不覆盖已发布权重；last.pt 是便利副本，不供 watcher 使用。
- watcher 只监听最终 epoch 文件，忽略 .tmp；从 epoch 1 向后按序评估，在独立进程运行 tracking.test --split validation，结果先写私有 partial 目录，验证 metrics/序列覆盖/权重与 manifest SHA/seed/epoch/NFE 等后再原子发布，存在 .complete.json 才算成功。独立评估记录 AUC、DP20、IoU、FPS、预测、曲线、域结果及实际缺失/跳过数。
- 每轮结果汇总 evaluation/epochs.csv，按已验证 epoch 递增；不自动用 validation 控制 LR、early stop、回写训练、选型或覆盖 checkpoint。
- 恢复需同 run、同配置/seed/manifest/后端、连续 epoch 前缀，--resume 路径指向最新 immutable epoch（不是 last.pt）。已有评估逐个校验 SHA+协议后跳过，未评估者补齐；损坏/配置冲突/空缺显式失败。评估失败保留 partial 日志，不能写成功标记；supervisor 自己的训练子进程停止/记录失败。不得通过删除权重或手造 status 掩盖问题。
- 若独立 watcher 异常，查明错误、确认不存在旧进程并核对目录，再按已保存权重执行真实断点恢复或补评（不是不带 --resume 直接覆盖既有 run）。确认与原实验必需字段及 manifest SHA/seed/backend/NFE 一致。独立 watcher 可通过 --help 查看单独启动方式；需要真实 train_status 文件。文件级锁在本地支持 flock 的 Linux 文件系统上运行；网络存储语义需另验证。

## 6. 四组和后续扩散对象实验（同一套协议）

先 KP3 真实训练启动且确认独立评估正常；本轮不等待所有变体的完整研究论证才开始这项主任务，也不要同时开启多个会争抢资源的实验。资源允许后依次执行 KT0–KT3（旧 KT3 路线）和 KP0–KP3（共享增强）四组；A/B 交互效应：KP3−KP1−KP2+KP0，明确单 seed exploratory，至少 3 paired seeds 再讨论稳定性。不要拿不同 encoder、采样、训练配置、数据划分的结果直接作为 Diffusion×Mamba 协同。
```bash
# --execute 前先 dry-run 核对全部真实命令，避免重复占 GPU。
python -m scripts.run_matrix --manifest "$MANIFEST" --config "$DATA_CFG" --stage KP --out runs/hot2023_KP_v044 \
  --device "$TRAIN_GPU" --eval-device "$EVAL_GPU" --backend native --epochs 30 \
  --batch-size 4 --seeds 0 1 2 --primary-nfe 4 --nfe 1 2 4 8 --breakdown --execute
python -m scripts.summarize --runs runs/hot2023_KP_v044 --validation-epoch 30 --out runs/hot2023_KP_v044/summary
```
matrix 在官方协议下调用同一 supervisor；各 epoch 一次主 NFE 评估，最终固定 epoch 才追加其他 NFE 和 profile。direct 模型一次解码。按 15/16/25 bands、原精度和设备测参数、显存、FLOPs（operator profiler 覆盖有限要注明）、端到端 FPS 与 model-only FPS、缓存 bytes；不要用 CPU synthetic 速度作 GPU 结论。
KPA 逐项独立训练；KPX 的 balanced replacement 版本不适用全量不放回主协议，不能偷偷改变；其他选项通过 --variants 明确列出。只有四组取得真实证据后，再对 response、box、points、latent、residual、trajectory 等对象设计匹配的 KP shared encoder、同等数据/训练/预算与各自必要监督；旧 KB 对照保留但不冒充共享 KP 对象对照，latent codec 仅用 training 拟合。不得现在就断言最佳路线。

## 7. 实际运行验收、交付与诚实状态

### 7.1 Codex 必须逐项确认，不以计划替代执行

| 阶段 | 验收证据 |
| --- | --- |
| 环境 | SSTtrack_newenv 的实际 sys.executable、conda/pip 快照、缺失依赖安装结果和 native GPU forward/backward |
| 源码 | 固定提交、具体文件及函数、实际 diff、回归测试 |
| 训练框架 | 2B 实际调用图、结构等价对拍、统一工厂和训练器、梯度累积及严格 resume、内部无 val loader |
| 数据 | HOT2023 实际根目录、training/validation 各域与序列/帧统计、manifest 与完整审计日志；没有第三划分 |
| 模型 | 实际各域 batch、mask、梯度、状态变化、预测、显存和指标对拍结果 |
| 启动 | supervisor/train/watch 的真实 PID、实际启动命令与 GPU、非 synthetic 首个 optimizer step/epoch 日志 |
| 保存 | epoch_001.pt 等不可覆盖权重，训练参数/epoch/manifest identity |
| 测试 | 每轮 validation 测试启动与结束日志、每序列预测、metrics.json、.complete.json，epochs.csv 对应 epoch |
| 恢复 | 一次受控恢复检查及无重复评估；故障时补评，不篡改日志或伪造成功 |

将当前超时状态（正在执行依赖安装/预检/训练/排队测试）、任务进展、日志路径及后续查看命令写入本地运行说明。不要因为第一轮训练耗时较长就人为终止任务；实际检查训练是否活跃、loss 输出、GPU 使用状态及故障；若首个 epoch 尚未保存，明确报告“训练已启动，独立评估进程正在等待权重”，不能编造首轮测试指标。最终完成标准是训练指定总 epoch 全部生成 checkpoint 且 validation 独立测试同样全部成功，并通过数量及 identity 对账。若 Codex 会话结束，nohup/服务器调度器需保持已授权任务运行，并如实记录是否存活；不能承诺未启动任务会自动运行。

### 7.2 文件及日志

在用户项目保存：source evidence、文件修改清单、真实 git diff、数据与去重审计摘要、所有单测日志、native 与三域预检输出、环境/显存记录、训练及 watcher 实际 PID、启动命令、逐轮结果表/轨迹预测/成功精度曲线、异常和未落实事项。把 finished/started/preflight/blocked/not_run 明确分开；无数据/GPU、无法访问代码、未通过测试时报告具体阻塞和实际已做内容，不伪造成功。源码证据证明可借鉴机制而非性能提升。若缺少关键条件，暂停正式训练等用户提供；不要无限编造修复或擅自改变研究目标。
