# Diffusion-Mamba-HST v0.5.3 — 数据、训练、测试与评估全链路对齐专项任务

> Codex 独立执行提示词。基于当前 v0.5.2 KPF4 项目及其日志、历史问答、源代码审查；本轮只做工程正确性、协议一致性、可复现性与必要缺陷修复，不进行新的模型方法设计，不安排模型消融。先诊断，后修复，验收通过后才启动必要的正式训练。

## 0. 职责及不可逾越的边界

你是一名负责高光谱单目标跟踪项目维护、复现和实验的科研工程师。直接在科研服务器的当前项目工作区执行任务，而不是只生成方案或伪代码。使用 SSTtrack_newenv 环境，先检查真实路径、GPU、CUDA、PyTorch、Mamba 扩展、数据、依赖和已有进程。缺失依赖按实际兼容性安装并记录版本，不随意升级可用环境、不破坏其他实验。无数据或 GPU 时做能完成的源码审查和 CPU 验收，明确阻塞，不虚构 GPU 结果。

本轮目标不是通过堆叠模块提高指标，而是先把 Diffusion-Mamba-HST 建立成与 SSTtrack、CSSTrack、DaSSP-Net 等高光谱跟踪项目语义一致、结果可信的研究基线。

硬性规定：

- 保留当前 KPF4 的 Backbone、光谱-空间视觉编码、伪彩色交互、Mamba、Diffusion Decoder、定位头及其现有接口、总体训练目标。除确认存在的实现错误外，不引入新方法、新损失、新辅助头、Anchor/Reference Box、阈值门控、启发式恢复、额外记忆模块、GT 历史框输入或另一个跟踪器。
- 不把 SST-SAMTrack、BiSSTDiffTrack 的方法迁入本工程；不使用这些项目的结构偏好代替本项目的源码证据。
- HOT2023 training 目录用于训练，覆盖所有合法样本；validation 目录直接作为最终测试集，进行完整 OPE。不得额外划分验证集，不构造 trainval，不把 validation 加入训练、归一化统计计算、调参、早停或模型结构选择。逐轮报告测试结果仅作固定协议下的观测，不能据其反复调整超参数后再宣称是独立测试结果。
- VIS/Red-NIR/NIR 使用实际原生解码通道数（通常分别为16/15/25，以数据和传感器布局核验为准）。32 是参考项目中可能出现的 batch size，而不是统一光谱维数的依据。不进行补零到 25/32 通道、光谱重复、任意波段乱序或跨域光谱插值。
- 现有同域 batch 策略继续保留；允许为空间尺寸进行几何填充、为变长时间序列进行有 mask 的时间填充，必须与光谱填充严格区分。
- 不把参考项目某个经验参数直接复制过来；必须区分协议对齐、数学正确性、实现差异和方法差异。
- 不加模型消融实验，不进行宽泛超参数搜索，不因低指标就更换预训练权重、冻结策略、训练轮数、输入分辨率、NFE 或损失权重。
- 不能假定所有历史结论仍属于最新源码；先确认服务器 HEAD、实际运行配置与仓库快照。以下路径和数字是审计入口，不是忽略本地差异的理由。
- 不停止已有训练/测试，不覆盖原 checkpoint/日志，不删除数据，不未经授权向外部上传源码、数据、权重或科研日志。默认在独立分支或工作树和独立 output 下实施；不直接推送远程。
- 分阶段完成以下工作并实际记录命令、退出码、源码行号、测得数据和未完成原因。不要用“预期通过”冒充“已经通过”。

## 1. 冻结现状、源码溯源与参考项目学习（阶段 A，只读）

### 1.1 当前工程定位

前次审查定位的 GitHub 快照：

- https://github.com/zhouyiqingzyq-web/Diffusion_Mamba_HOT.git
- 已审查 commit: 8faedebf85dd9ffbac8e552669d4f472497e51f2
- 仓库内快照目录: Diffusion-Mamba-HST_v0.5.2-work/Diffusion-Mamba-HST/
- 主方法 KPF4；正式配置入口 experiments/dmhst/hot2023/kpf4_v052.yaml。必须追踪实际 CLI 和所有 YAML 合并后的 resolved config，而非只读取基础 kpf4.yaml。
- 上次所见配置涉及 batch size 8、梯度累计 2、1–3 个有效搜索时序位置、最大长度 3、NFE 4、30 epochs、seed 0，以实际运行日志为准。max_bands=25 若确为输入检查上限，不等同于将所有域填充到25通道。

记录 git status、commit、分支、运行中进程及其配置、数据根路径、三域路径、全部 checkpoint 文件及 hash、实际预训练权重和训练权重来源、日志、服务器现有 conda 包和 GPU 空闲情况。保存当前代码的可重现快照。

重点读透：

- lib/data/hsi_reader.py（decode_paired 和各数据域解码）
- lib/train/data/kpf4_dataset.py、kpf4_sampler.py、kpf4_processing.py
- lib/train/actors/kpf4.py
- lib/train/trainers/base_trainer.py、tracker_trainer.py、lib/train/train_script.py
- lib/models/dmhst/tracker.py、pretrained_vit.py 及 KPF4 真实调用的 diffusion、Mamba、光谱适配模块
- lib/utils/box_ops.py 及实际坐标、网格、损失、mask 函数
- lib/test/tracker/dmhst.py、lib/test/evaluation/runner.py、metrics.py
- scripts/watch_epochs.py、scripts/audit_v052_pairs.py、scripts/dry_sweep_v052_loader.py
- experiments、configs、tests、docs、训练及测试日志、历史 Codex 问答。

若文件移动、命名变化或配置不同，先搜索定义与调用链，记录实际路径，不能新建一套不被入口调用的同名实现。

特别注意：原版本 checkpoint 可能检查源码 digest（此前在 tracker 加载链中发现）。复查原权重必须使用与其相符的原始源码快照，不得禁用 digest 校验、不以 strict=False 混装新模型。旧版本诊断尽量采用只读调用或外置 trace/hook，并记录其身份；新修订 checkpoint 使用新版独立目录。

### 1.2 真实参考源码（不只看论文）

至少阅读并标注 commit 的参考来源：

| 工程 | 建议审查范围 | 本轮用途 |
|---|---|---|
| SSTtrack — https://github.com/YZCU/SSTtrack | 前次审查 commit 3e001ba405cc1f32c4f08f013d69452a16f0d792；找到实际数据读取、sampler、processing、训练、tracker、评估、README | HSI 域读取、帧抽样、裁剪映射、OPE、训练/测试框架 |
| CSSTrack — https://github.com/hscv/CSSTrack.git | commit 00cccaa336183fc4a909e106b3000d5954d9e017；前次路径 CSSTrack-HOT2020/，定位 lib/train、lib/test、experiments 中的真实实现 | HSI+伪彩加载、时序样本构造、同步变换、目标中心坐标、预测回原图 |
| DaSSP-Net | 已知参考快照 dd78e70e9abd1b3f340d442819927bef8a26c593；从已有来源清单定位实际仓库和分支，不猜测 URL | 16/25等原生波段、伪彩交互、三域统一训练、数据张量语义、配置、结果格式 |
| HyperTrack、HoTMoE、其他已获取的 HST 官方代码 | 核实真实 .py、可运行入口与 commit 后再引用 | 多域、多波段、数据协议交叉核对 |
| OSTrack、ODTrack、DiffusionTrack、DeTrack、官方 Mamba（若已获取） | 只检查当前实现所依赖的真实代码/接口 | 定位头、训练/推理语义、扩散时间步、状态缓存与因果性；不是新增模型的理由 |

参考项目可能使用不同 HOT 年份、传感器格式、模板/搜索尺寸、网络或评测协议。只能继承经过验证的通用逻辑，禁止整套盲拷贝。

形成 docs/v053/source_alignment.md 和 source_alignment.tsv，逐项记录：参考项目、commit、文件、函数/行号、参考行为、当前行为、是否等价、证据、修复必要性、测试用例。明确区分“实际读到源码”“由论文了解到”“暂未获取/未核实”。不能访问的仓库列为阻塞，不伪造代码引用。

### 1.3 历史指标定位（仅作审计背景）

此前截图中的 v0.4.7 KPF3（NFE4）epoch10 AUC/DP20=27.37%/42.96%，epoch11=28.22%/41.96%，epoch12=19.38%/28.69%。此前检查 v0.5.2 记录的 epoch1 为 AUC26.82%、DP20 43.98%，其中 VIS 19.62/33.70，NIR 43.18/67.73，Red-NIR 12.31/22.17（%）。当时看到的验证集总计 87 个序列、28,330 帧。这些是不同版本/时间点的历史记录，不是 v0.5.3 成绩；不根据它们直接断言定位错误、过拟合或 Mamba 无效。

读取服务器上更新的完整日志和 per-sequence 结果，优先核实实际版本、epoch、指标口径、是否完整、是否使用相同 checkpoint 或同序列集合。不要用不完整结果计算最终 AUC。

## 2. 先建立现有权重的诊断基线（阶段 B1，先于训练和修代码）

选择现有已完整测试的代表 checkpoint（例如已具备的早期/中期/下降轮次，按实际文件），使用原始匹配源码、固定现有协议、固定种子、NFE4 复算与历史日志对照。不得改变正式输出，也不得用测试 GT 辅助跟踪。诊断结果写独立目录。

对 training 中固定代表性样本进行 GT 辅助的单步诊断：选择各域、尺度、边界、快速运动、遮挡/缺失等真实样本，检查以合法 GT 中心定义的搜索裁剪下的定位能力；这只是工程排查，绝不是正式测试。与不输入 GT 的逐帧训练序列回放比较，定位是识别能力低还是闭环搜索漂移问题。

按现有模型接口使用只读 trace 剖析 base 定位输出、diffusion final 输出、噪声到最终状态、各步残差、响应峰值、clamp 饱和率、argmax 平局情况、尺寸/偏移解码、第一次失跟位置、目标是否仍在搜索范围。不得把这些诊断当作训练消融；不得把中间头作为替代的正式 tracker。若观察 Hann window，仅在离线 readout 诊断中讨论参考实现及其输入数值域，默认仍保持当前正式解码；不能把窗函数直接乘负值 logit 或引入经验阈值。

核心判别：

- 原图裁剪与反投影失配：优先修坐标/预处理。
- 在 GT 合法裁剪内即定位差：继续检查输入、监督、权重加载、特征尺度和 diffusion 训练-推理一致性。
- 单步稳定但自回归结果崩溃：定位首次漂移和时序状态/裁剪分布的差异。
- 原始与兼容指标不同：优先厘清评测定义，而非改变模型。
- 如旧 checkpoint 不存在或来源不可验证，记录原因；仍可做独立确定性几何与最小真实样本测试，不宣称完成历史回放。

输出 diagnostics/ 下的原始预测、逐帧 trace、对比图、实际命令和报告。任何包含数据、GT 的可视化保持本地。

## 3. 数据读取、光谱与伪彩色统一：必须落到 Dataset 和 Reader

### 3.1 split 与清单

从 training、validation 真实目录及标注重新生成可复查 manifest，按域/序列/帧枚举，记录：

split、sensor/domain、sequence_id、frame_id、raw_path、fc_path、annotation_row、帧数、图像 H/W、原始 dtype、解码 C、布局/波段顺序、可见性与有效性、缺失原因、文件指纹。

逐项审计：

1. 原始 HSI 与伪彩图是否同一拍摄帧、是否完成正确的空间配准，不能只因为 filename stem 或尺寸一致就断言对齐；明确帧号排序策略，自然排序；处理 0/1 起始编号、缺帧、重复帧名、标签长度不一致。
2. 核对 raw mosaic 与已解码 HSI cube 的格式；禁止将空间拼接 raw 当成普通多通道图；按实际传感器布局恢复正确 band index。对 H/W/C 维度、步幅、dtype、端序进行测试。
3. 伪彩色保持数据集原有定义，区分独立 FC 文件、项目生成的伪彩及分组选取波段；检查 OpenCV BGR→RGB 是否恰好一次。
4. 全域 decode_paired 成功率、读取异常不能悄悄跳过。对路径 containment 和 cross-split 指纹进行核验。此前历史审计报告曾出现 71 个同图不同目标的记录；核对它们是否确属不同跟踪目标及本数据集协议，不擅自删除、更不宣称 split 完全无重复。按官方 split 报告风险。
5. 保留原始标注。明确 invalid/absent 是数据定义、几何失败还是处理错误。不能把普通可见帧全部错误地标为遮挡或把无效帧当作背景负例。
6. 验证所有输入来自指定 split。统计必须以 training 为主；validation 只进行数据完整性检查和固定测试，不用其数值构造训练变换。

### 3.2 原生波段、数值归一化与双模态交互接口

保持 15/16/25 等原生维数；各域按实际数据独立调用相应 adapter，同域样本 batch 内自然叠加，禁止为了 collate 方便统一补光谱通道。

对现有 configs/hot2023.server.yaml 等配置中的 1023 除数追溯其传感器量化依据。固定除数并非必然错误，但要验证真实读入 dtype、有效位深、raw min/max/percentile、逐波段动态范围、饱和/异常像素、归一化后范围、target/background 对比和 Backbone/adapter 输入输出 RMS。参考 SSTtrack 的实际 cube 归一化及 CSSTrack/DaSSP-Net 的逐波段/伪彩预处理语义，记录差异；不得未经验证将原生数据统一 quantize 至 uint8 或机械使用按帧 min-max。

明确各路流程：

HSI raw → 传感器解码 → 原生 HSI → 同一个空间裁剪 → HSI 变换 → 原生波段 adapter；
FC → 真实 RGB 通道顺序 → 同一个空间裁剪 → 对应 RGB 归一化 → 预训练视觉分支。

RGB ImageNet mean/std 仅在符合当前预训练模型输入语义的分支使用；不要把三通道统计套到 15/16/25 通道。核对增强前后输入范围及填充值（归一化前/后），模板和搜索几何使用同一惯例，同一帧双模态共享裁剪、resize、flip 和空间 mask。不得把伪彩分组替代全部原生 HSI，或修改已有模型交互结构。

归一化改变仅在真实传感器来源、分布和可重复检查证明确有错误时实施。证据不足则保留并报告，而不是同时试多种归一化利用测试集选最佳。

## 4. 样本覆盖、抽帧、时序及 batch 语义

围绕 DomainBatchSampler、KPF4ClipDataset 和真实 batch 日志进行一次 CPU 全量 dry sweep，并在实际 train loader 再验证。

- 建立 eligible terminal anchor 的精确定义：是什么帧、何种标注合法、模板和历史是否具备、短序列处理规则、无法构造 clip 的原因。全量训练指每 epoch 所有合法 terminal anchors 恰好一次并可核对；同时报告原始 frame 数、可进入模板/历史/终端的帧数，不谎称所有物理帧均为合法终端监督。历史 109 训练序列、33,329 eligible anchors（VIS18819/NIR8136/Red-NIR6374）、4167 microbatches 等只作比对，从实际数据重算。
- 同域 batch、每 epoch 随机排列不放回、域顺序随机且可重现。保证 domain tail batch 不被 drop_last 或 DDP padding 静默丢弃/重复；若多卡，检查跨 rank 的样本 ID、同步步数和统计合并。默认沿用实际单卡训练。
- 按序列/域报告 anchor count、used once、duplicate、missing、rejected、batch 数、optimizer step 数；漏采样为失败，不以 random replacement 或固定 samples_per_epoch 掩盖。
- 训练允许非连续有序搜索帧，采样中心可基于训练标注；模板和所有历史视觉帧必须因果早于当前搜索真实帧，不用将来的视觉信息或 GT 条件。对当前 clip span、连续采样概率、搜索长度、时间 padding 作真实分布统计，不能简单改成严格连续或照搬参考 max_gap。若当前采样允许同一帧合法复用，明确其语义；除显式 padding 外，不把重复帧当作新的状态步。
- 从真实 batch 中记录模板/搜索 frame ids、间隔、目标尺度、位移、中心抖动、目标被裁切比例、超出搜索区域比例、帧有效性、每域训练曝光数。训练裁剪跟随当前 GT 及数据增强，与测试使用上一预测框的 OPE 是不同阶段，不等同于 GT 输入模型，更不能将训练 GT 当作历史状态传递给 Mamba。
- 时间 padding 只标记无效位置，不能参与 loss 归一化、视觉 feature state 写入或 diffusion target；样本身份保持一致。
- 对 worker 随机数、sampler.set_epoch、恢复 epoch、梯度累计、tail 的最后 step 进行确定性测试。禁止通过多取随机样本来凑整批。不得盲目复制参考项目固定每轮采样数。

输出 training_manifest、coverage_epoch_*.json、domain_coverage.csv、sampling_distribution.csv，带实际样本 ID 或 hash，证据可复查。

## 5. 原图→裁剪→响应网格→原图：P0 缺陷修复专项

这是本轮最高优先级。仔细对照 SSTtrack/CSSTrack 的 sample_target、transform_image_to_crop、processing、tracker map_box_back 等真实函数。参考项目整数裁剪 + resize 的坐标习惯不必和当前连续 grid_sample 完全相同。必须保证本项目正反变换是**同一个几何契约**，而不是在单边套用参考公式。

建立统一可序列化 CropTransform，或复用已有等价结构，不随意改网络张量接口。保存原图 H/W、实际裁剪 origin、边长/宽高、输入输出尺寸、像素中心定义、resize scale、插值与 align_corners、padding 四边、flip/其他增强变换。训练/测试使用同一 crop 和 box 转换实现或严格等价测试。

对当前采用连续裁剪的分支，以实际代码定义为准：若正变换为 x'=(x-left)/L、y'=(y-top)/L、w'=w/L、h'=h/L，则逆变换必须使用同一真实 left/top/L；不能用未取整目标中心或另一个 crop_factor 重算。grid_sample align_corners=False 对应像素中心，不能混用 align_corners=True 或参考实现的 (crop_sz-1)/2。明确 xywh/xyxy/cxcywh 和归一化单位，各功能只转换一次。

Golden case（针对该连续坐标约定）：

- 裁剪 left=100, top=50, L=320；原图 GT xywh=(193,133,40,20)。
- GT 归一化 cxcywh=(0.353125,0.290625,0.125,0.0625)。
- 若响应网格 16×16、cell center 定义为 (index+0.5)/size，则中心 row=4,col=5（flatten index=69）；以 cell center 为基准的 cell-unit offset 为 (0.15,0.15)；若 size 编码为 2×normalized_size−1，期望 (-0.75,-0.875)。
- 必须用真实编码器、真实 head 解码函数和 tracker 逆映射验证，而非测试独立手写的同一公式。若实际参数化不同，写明等价 expected 值和证明。

必须覆盖：非正方形响应图（如5×7）、X/Y 顺序、行列 flatten、单位宽高、多尺度、非整数中心、奇偶尺寸、裁剪超出原图四边/四角、填充、极小目标、完全无覆盖、目标中心恰在 crop 边界、水平翻转、连续随机 10,000 个合法 box round trip，以及带真实像素坐标编码的 synthetic ramp/棋盘，验证裁剪图像与 GT 正反映射一致。浮点 round-trip 建议绝对误差≤1e-3 px（浮点范围合适时）；离散 resize 的像素容差必须由契约解释，禁止放宽阈值掩盖系统偏差。

已发现的需要复核并修复的实现风险：

- 前次审查 kpf4_processing.py 中 center_in_crop/geom_representable 等几何有效性在 flip 前计算，flip 后未按最终 box 更新；边界上的 0→1 可能改变合法网格索引。检查所有几何变换之后重新计算几何有效性与监督 mask；记录翻转，用 inverse 正确恢复坐标。若最新源码已修复，补测试即可。
- spatial_padding 已返回但当前 actor 可能未消费。核对全 padding crop 是否进入模型、是否产生任意响应监督。参考领域实现，完全无有效像素必须在进入正常监督路径前识别；允许有界确定性的同 anchor 重试或显式 invalid 标记/报错，不能悄悄换样本或无限重采样。部分 padding 的填充值、输入语义、loss 可表示性按实际证明处理，不随意引入新 attention gate。
- 图像 flip、框 flip、空间 mask、伪彩图、HSI、最终 response GT 必须一致。
- 训练 response GT、diffusion target、inference readout 应共享同一坐标参数化。核对 stride 是否由特征网格实际尺寸计算，而非硬编码。
- 输出 clipping 仅按已明确的图像范围/框定义执行；核查其位置与作用，不能用隐含 clamp 掩盖逆映射错误。

提交 tests 中的可自动执行用例和真实数据 overlay（同一帧原图/HSI/FC crop、GT、response target、预测回投影）。输出 crop_audit.json，逐类记录最大/均值误差和失败例，不能只给一张示意图。

## 6. Mamba 因果状态、扩散监督与定位损失审计

### 6.1 Mamba 真正学习跨帧视觉特征

追踪从 Dataset → Actor → backbone → Mamba → Decoder 的真实张量和可选参数。明确状态是跨帧视觉 token、内部 recurrence/cache 还是空间/光谱序列上的 scan；不能把仅在单帧 token 上的 Mamba 运算说成跨帧学习。记录 tensor shape、帧轴、scan 方向、状态生命周期、detach 位置及参与梯度情况。

- GT 仅可用于训练样本裁剪、合法增强、标签构造、监督以及首次 OPE 初始化；不能把历史真值 bbox、GT 位移、GT 未来信息作为跨帧条件/状态偷偷传入 Mamba 或 decoder。区分当前帧 diffusion 的合法加噪 GT target 与视觉条件路径，不能把合法扩散监督误称为泄漏。
- 训练时按时间顺序处理真实搜索帧，前帧视觉状态传递到后帧；padding 不推进状态；不同样本/序列/域的状态隔离，新序列初始化/reset。明确训练展开和 inference cache 的数学等价条件。
- 推理每真实帧仅一次状态推进；若 DDIM NFE 多次调用 denoiser，检查视觉 Mamba state 不被同帧反复推进，最后按原模型语义提交状态一次。
- 因果测试：在固定预处理后的输入张量、固定噪声与种子时替换未来视觉帧，早期视觉条件/预测不变；单独改变历史 GT 元数据但保持裁剪及合法监督输入不变，当前纯视觉 condition/cache 不变；不能用改变 crop 导致变化来错误判断 GT 泄漏。
- 视觉依赖测试：改变合法历史帧像素或历史视觉 token 后，检测当前状态/输出的实际变化；检查 state 对历史视觉输入及 Mamba 参数的梯度，排除 no_grad/detach 或状态被覆盖等意外。状态等价测试要以实际 Mamba 内核精度合理设容差。
- 测试 reset、不同样本顺序、空/短 clip、domain 切换、pad；保证不会跨序列串扰。
- 本轮仅修复明确的错误，不新增时序模型、长短时记忆、可靠性门、GT 框运动分支，也不以性能下降为理由删除现有 Mamba。

### 6.2 Diffusion 数学契约和监督一致性

逐代码核对现有 KPF4 的扩散对象定义（例如定位状态残差还是其他变量，以真实调用为准）、变量表示和范围、条件注入、time embedding、q_sample、训练预测类型、DDIM 更新、最终 base+residual 合成、clamp、定位读出。记录作为 diffusion condition 的实际视觉特征、GT 噪声路径和训练/推理差异。

对之前审查的 residual x0 训练、75% 均匀时间步 + 25% NFE4 网格的实现重新核对配置/代码；若是当前设计，保持不变。用固定 x0、epsilon、t 和 oracle denoiser 验证 q_sample 到反推、最后 timestep、schedule index、dtype、广播及 NFE4 路径。检查 train 与 inference 是否使用同一种预测参数化（x0/eps/v 不得混用），base 是否意外重复加两次，响应边界和 offset/size 的可表示性一致。

监督检查：

- 分清 frame_valid、annotation_valid、visible、geom_representable、center_in_crop、temporal padding、spatial_padding 与任务中真正有监督的样本。visible/真实帧存在不等于中心在 crop 内；不同任务允许不同 mask，但必须成文、有测试、不能发生同一定位对象互相矛盾的监督。
- base score/heatmap、base box、final localization、diffusion loss 使用与各自任务语义相符的有效位置，禁止在不可表示的 GT box 上回归莫名的边界值；明确目标出界时是否保留合法负样本 score 监督，不能一刀切。
- loss 归一化按真实有效元素/帧，以及当前任务约定明确 numerator、denominator。特别审查 lib/utils/box_ops.py 的 masked_mean：若使用 x*mask，NaN*0 仍为 NaN。保证无效 target 在参与 log/IoU/除法前安全化，再按 mask 选择有效元素，不能只在最后 nan_to_num 隐藏有效样本异常。零有效项的结果需有限且梯度语义正确；有效项出现非有限值直接报告。
- 确认不同 clip 长度、tail batch、同域 batch、梯度累计的 reduction 语义。记录真实 per-loss 分子/分母和每次 optimizer step 有效样本量；用固定噪声比较相同样本组成的完整批与 microbatch 累计梯度（关闭导致非确定性的因素），重点测试不同有效帧数和最后不足累计步数的情况。若目标函数是按有效帧加权，就不能将各 microbatch 均值无条件平均；若原设计明确按 clip 平均，不擅自改为按帧。
- 用合成边界样本证明 diffusion 定义、response GT、box GT、最终解码、mask、反向梯度一致。记录有效样本比例、各域各项梯度和非有限数。禁止为了降低 loss 随意降低 loss 权重或 mask 掉困难合法样本。

## 7. 训练框架对齐：实际配置、优化器、恢复和日志

保持既有 lib/train/dataset、data、actors、trainers、train_script、models、experiments YAML 组织；参考 CSSTrack/SSTtrack 各目录的职责，补足必要模块而非另写脱节的训练框架。

审查实际 optimizer groups、requires_grad、初始化方式与权重 load report。此前审阅 pretrained_vit.py 发现 patch/CLS/pos 等与前8层冻结、后4层训练的配置语义；此前记录新模块 LR=1e-4、后4层=1e-5、AdamW、grad clip=1、warmup cosine 等，与参考方法的调度/clip 不一定相同。必须重查真实 resolved config 和 named_parameters，不能因为参考代码使用另一数值就修改。记录各组参数数量、真实学习率、weight decay、实际更新前后范数、冻结层无梯度且参数不变、三域 adapter 梯度路径、Diffusion/Mamba 的梯度情况。若发现应训参数未进 optimizer、错误冻结/权重加载则按实修复。

训练规范：

1. 原生域 batch 输入、梯度累计、AMP、clip 应分别核验；先 unscale 再做正确的梯度 clip，scheduler 按既定 optimizer-step/epoch 语义，AMP 跳步时保持计数一致。保证 tail 处理、loss 数值和更新次数。
2. 仅 training 做正常监督。可使用固定 training 样本进行小范围诊断过拟合/梯度测试，但不是新增验证集，不从中选方法，不使用 validation 做调参。
3. 训练监控区分 base/final 的真实指标与随机 timestep 下的训练 IoU。记录 timestep 分布；不能把 teacher-supervised 或 random-noise IoU 当成 OPE AUC。
4. 每 epoch 必须保存完整可恢复 checkpoint，含 model/optimizer/scheduler/scaler、epoch/global_step、配置与源码/数据身份、必要 RNG/sampler 信息。使用临时文件写完并原子 rename，watcher 只处理完成且可正常读取的 checkpoint。记录文件 SHA256。恢复测试需验证下一批 ID/step/LR 等。
5. 输出 stdout + 结构化日志（csv/jsonl，若原工程已有 writer 则兼容）；每 epoch 统计所有域且按真实总数量聚合，而非平均各域均值；保留 batch 级诊断和溯源。
6. 原有 30 epochs、NFE4、seed0、batch/accum、采样、Backbone、损失权重等若有效保持。仅在必要正确性修复导致必须修改时才变动，并列明理由、影响及用户需要确认的决策。

建议训练日志字段：run_id、commit、epoch、microbatch、optimizer_step、domain、sample_count、valid_frame_count、valid_localization_count、各 loss 的 sum/count/mean、base/final train IoU 定义、lr_by_group、grad_norm_pre/post_clip、AMP_scale、skipped_step、data_time、step_time、显存、coverage_count、checkpoint_hash。保留异常样本 ID 和 trace，不能静默捕获异常后继续。

## 8. 正式 inference、OPE、评估及结果输出

### 8.1 和领域 tracker 语义对齐

严格按 validation 官方序列清单逐帧测试：

初始化仅首帧 image+GT bbox → 保存模板及初始合法状态 → 后续帧使用上一帧预测和当前图像定义搜索区域 → current visual features → Mamba causal state → diffusion NFE4 和原定位头 → 按唯一坐标契约 map back → 保存预测 → 进入下一帧。

除首帧外，tracker API 不接收 GT/invisible/未来帧；由评估器独立访问标签。禁止中途 GT 重置、用 GT 判断交互、用未来伪彩帧，禁止无说明自动跳序列或空帧后复制预测。固定随机数协议、checkpoint、config、NFE 和序列集合。验证同一 checkpoint 再跑可复现；如 CUDA 不完全确定，记录实际误差和边界。

### 8.2 指标必须可比，但不篡改历史口径

前次审查发现当前主 evaluator 与参考项目可能存在首帧是否计分、无效帧计分、连续几何/含边界像素 IoU、成功阈值、序列平均/帧平均的差异。不要见到论文数值就直接比较。

阅读 SSTtrack、CSSTrack 的实际 evaluation 代码，明确当前主指标的定义，保留历史同口径指标作为 continuity metric；若参考协议可实现，使用**同一批预测**计算第二套明确命名的 official-compatible 指标（官方工具未验证时只能称 reference-compatible，不得虚称官方）。例如此前源码观察现有默认可能剔除初始化/invalid、采用连续坐标；参考实现可能计入首帧、采用含边界像素等，均以源码及真实黄金测试确认。不能择优报告两套中较高者。

验证 perfect prediction、固定偏移、相切/无交、1 pixel box、invalid、首帧、空序列、不同长度序列等的预期。明确 AUC 是成功率曲线的实际积分/离散均值方法，DP@20 的阈值边界和中心计算。聚合须按声明的序列/帧权重，打印 numerator/denominator、阈值网格与有效 frame count。

历史 87 个序列、28,330 帧及分域示例 VIS46/20,022、NIR30/4,822、Red-NIR11/3,486 仅用于核验实际 manifest，不能将这些直接作为硬编码分母。每轮必须覆盖所有应测试序列，若文件缺失或帧长不符，则 fail/标为 incomplete，不给最终汇总，禁止补齐虚假预测。所有域分别报告 AUC、DP20、序列数、帧数、曲线，再报告明确定义的 overall。

### 8.3 FPS 与复杂度

前次代码 track_sequence 可能在调用 track_paired(decode_paired(...)) 之后才在 tracker 内开始计时，因此已有 FPS 标签不一定包含 raw/FC decoding。核实真实计时边界、GPU 同步。区分：

- IO/decode time：raw HSI、FC 读取和解码；
- preprocessing + crop；
- backbone/Mamba/condition；
- diffusion（报告 NFE 及各步）；
- map back/postprocessing；
- tracker compute FPS 与含读取的端到端 FPS（排除/包含初始化分别说明）；
- serialization/metric 独立计时。

CPU wall clock、GPU CUDA event/同步，记录 warmup、设备、精度、batch=1、域/分辨率。统计 Params（total/trainable）、可可靠统计的 MACs/FLOPs、GPU 峰值显存、每帧实际调用次数。若第三方 profiler 不支持 native selective_scan，注明算子遗漏/解析依据，不伪造完整 FLOPs。本轮 profiling 仅针对固定原模型，不做 NFE 扫描或模型消融。

### 8.4 独立逐 epoch watcher

训练进程与独立测试进程解耦（有空闲两卡时训练 GPU0、测试 GPU1，实际 GPU 由服务器占用及配置决定）。仍保留 scripts/watch_epochs.py 或真实等价入口：

- checkpoint 原子写完才入队，从已有未评估 epoch 起按序评估，一轮恰好一次正常完成；记录 checkpoint hash/config hash/seed/进程身份/状态。
- watcher 可恢复，失败按明确规则重试或标记异常，不把部分序列汇总为完整轮次。若换权重、配置或源码 hash，不能复用旧结果。并发 watcher 用锁隔离，避免同一轮重复写结果。
- 如无独立 GPU，按现实资源安排非并发队列，避免抢占已有任务。正式训练不因一次评估错误而删除 checkpoint，也不提前停止已有运行。
- 每个完整 epoch 输出 per-sequence xywh 预测（文件行数与真实帧数相符）、per-frame time、metrics.json、per_sequence.csv、per_domain.csv、success/precision arrays 与曲线 PDF/PNG；兼容参考工程认可的结果路径/格式。epochs.csv 每个已完成的 run+epoch+checkpoint identity 一行，列含两套协议指标（定义清楚）、计数、FPS、NFE、状态、用时等。status.json 原子更新，epoch overview 不伪造缺失结果。
- 使用固定 30 epochs 协议（若实际既有配置不同先核实）。逐轮测试不允许驱动自动 early stop、超参选择或重新训练。

## 9. 修复范围、自动化验收、阶段门槛

根据阶段 A/B1 的证据，逐项登记问题类别：P0 已确认正确性错误；P1 待验证一致性风险；P2 可观测性/工程整理；Out of scope 方法探索。只有 P0 与有明确可重复证据的 P1 才修改核心数据或训练/推理行为，P2 不改变算法结果。逐项先建立失败用例，再修复，并记录 before/after。不要批量替换所有 preprocessing/sampler/decoder 以“对齐”。

保留原接口；增加必要 tests 和 scripts，命名遵循现有项目。有同功能脚本优先扩展。建议输出：

- docs/v053/source_alignment.md / source_alignment.tsv
- docs/v053/pipeline_audit.md（问题、证据、根因、修复与不修复项）
- docs/v053/runbook.md（真实可复制的训练/测试/watcher 命令）
- docs/v053/validation_report.md（测试结果、版本、资源、失败和限制）
- docs/v053/changes.md（diff、文件、修复原因、影响旧权重与否）
- experiments/dmhst/hot2023/ 下独立 v053 配置，仅在确有需要时增加；保存全部 resolved config，不修改历史配置。
- output/v053_pipeline/ 独立 run 下 diagnostics、data_audit、tests、train、evaluation、plots、environment、status。

验收门槛（按序执行；不能跳步宣称通过）：

| Gate | 实际必须完成的检查 | 通过依据 |
|---|---|---|
| G1 数据 | 三域真实 HSI/FC decode、配准、标注、split、全量 audit | 真实路径/数量/错误清单；无静默遗漏 |
| G2 采样几何 | 全量 sampler dry sweep、原生 C、时间 padding、10k 几何往返、真实 crop overlay | anchor 不漏不重、坐标误差符合契约、跨域与原图对齐 |
| G3 算法正确性 | loss/mask/finite、diffusion oracle、Mamba 因果/reset/state step、GT 缺省推理、冻结/梯度累计 | 确定性自动化测试与实际 tensor trace |
| G4 GPU 最小训练 | 原生三域真实 batch forward/backward/optimizer、native Mamba CUDA、AMP、resume | 实际 CUDA 日志、三域被正确更新、无 NaN/形状异常 |
| G5 端到端 | 小型实际训练保存 atomically、独立 watcher、真实 OPE、旧/参考评测兼容、完整日志 | 原始预测与 count、指标 golden tests、独立进程可恢复 |

如已有完整旧版实测可用，与新版在不改变方法的情况下复算同范围诊断，说明差异来源。G4/G5 的 GPU 小规模门槛是工程 preflight，不是模型方法消融；可用 training 进行过拟合 sanity check，有证据再解释；validation 若用于正式入口验收应固定协议报告，不据其结果调整模型。不能把过去的 59/69 等测试通过数字作为本轮通过证据。

若失败，停止启动新正式训练，修复有证据的具体问题后复测。无法修复或需要架构/协议更改时提供最小可复现案例并明确请求用户决策，不擅自改模型。若数据有坏样本需排除，单独列表、人为审批，不能将训练覆盖率重新定义成 100% 来隐藏排除。

## 10. 正式训练、测试与最终提交

阶段 C：在正式训练前运行全量 CPU 数据/采样审计 + 单元/集成测试 + CUDA preflight，保存上述证据。确认实际 train/test CLI（已有脚本优先），使用 SSTtrack_newenv，记录 CUDA_VISIBLE_DEVICES、conda activate、命令、log/PID 路径。根据服务器真实条件启动，不虚构 home 路径或数据位置。

阶段 D：如修复影响训练输入、坐标监督、优化器更新、因果状态或 checkpoint 兼容性，已通过所有适用 gates 后，从合规的原预训练权重开启独立 v0.5.3 正式训练，不把旧实验模型误作无污染预训练。若只修复 evaluator、日志、FPS 或可复现性，则优先对已有 checkpoint 进行重新评估，不无谓重复30轮训练。若发现没有实质缺陷，不为版本号制造修改。现存运行保留，资源不足则排队并报告。

阶段 E：按固定协议，每保存一个 epoch 完整权重后独立测试一次 validation，输出逐轮及分域结果。新训练与历史成绩分别标识；只有同一数据/指标/seed等协议可比才报告数值变化。即使新值降低也如实记录。不得提前承诺 AUC/DP 达到某目标，或以测试集选超参再报告无偏结果。

Codex 最终反馈按下列结构，不仅给建议：

1. 当前 commit、实际工程位置、环境、运行时 resolved config 和参考项目 commit。
2. 真实流程总览：数据/原生波段/FC → 裁剪、采样 → 模型 → 损失 → 保存 → OPE/评估，附实际调用路径及主要 tensor shape。
3. 已确认问题清单，证据定位、失败用例、修改前后行为；待验证问题和仍未证实的推断单列。
4. 逐文件修改清单、修改理由、引用的参考源码、模型结构保持情况、配置 diff。
5. G1–G5 每项真实 PASS/FAIL/BLOCKED、执行命令、输出目录、退出码、测试数及真实样本计数。列出未覆盖项和剩余风险。
6. 老版本 checkpoint 诊断、各域实测，明确指标口径、完整性和因果轨迹排查的结果。没有证据不得推断最终根因。
7. 当前训练与测试进程的真实状态、GPU、PID、run_id、checkpoint/日志/结果目录和最近完成 epoch；未启动就明确未启动及原因。
8. 可复现运行说明（环境、入口、YAML、数据、权重、测试/watcher、resume、评估）。
9. 下一阶段方法设计只给依据已证实的简短待研究问题；本轮不实施，不用方法改造掩盖流程缺陷。

最终目标是让本工程具有可信的高光谱目标跟踪数据协议、严格的坐标及监督契约、因果时序学习、可复现训练和完整 OPE 测试，再以真实实验决定 Diffusion+Mamba 后续技术路线。
