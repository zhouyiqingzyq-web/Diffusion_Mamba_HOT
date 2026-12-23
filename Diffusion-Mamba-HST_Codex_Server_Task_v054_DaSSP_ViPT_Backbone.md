# Diffusion–Mamba–HST v0.5.4：DaSSP-Net ViPT 骨干迁移与 HOT2023 工程对齐

## 0. 任务定位

在当前 Diffusion_Mamba_HOT 仓库实际最新版本上，继承此前 v0.5.3 R3 的工程对齐目标。本任务不重建 SST-SAMTrack、BiSSTDiffTrack 或 DaSSP-Net，也不另起一个与当前项目不兼容的训练框架。

本次唯一明确允许的模型方法层面变更：使用 DaSSP-Net 中面向 HSI 的真实 ViPT backbone 及可核实的对应预训练权重，替换当前 KPF4 的通用 ViT backbone 及其必要的输入输出适配。其余 KPF4 原有的光谱分组、Mamba 跨帧状态传播、条件扩散与定位解码、训练目标及推理过程原则上保留；如接口改变不可避免，最小化变动并明确记录，不得假称完全不变。先完成一条可靠主线，不开展结构消融，不以增加复杂模块掩盖工程问题。

在独立分支或独立实验配置中完成迁移（建议名称 v0.5.4-dassp-vipt；实际版本依据当前 HEAD 确认），不删除旧模型、配置、权重、训练结果，不停止正在执行的无关任务。旧版仍应可独立复现。

本文件为 Codex 的可执行任务说明；其中建议的新文件与参数均为目标接口，并非声称当前仓库已存在。不得声称完成尚未运行的检查、训练、测试或权重核验。

## 1. 源码学习、证据与迁移边界

首先检查目标仓库本地 Git 状态、当前提交、模型构造、配置、近期训练测试日志和实际训练入口：
- 目标仓库： https://github.com/zhouyiqingzyq-web/Diffusion_Mamba_HOT.git
- DaSSP-Net 官方仓库： https://github.com/hscv/DaSSP-Net
- CSSTrack： https://github.com/hscv/CSSTrack
- SSTtrack、HyperTrack、HoTMoE 等参考已存在的官方源码或科研服务器上的可核实仓库；不可凭名称猜测路径或实现。
- 如需核对 Mamba、扩散实现，仅追溯当前 KPF4 使用的具体源码及版本；不引入新的扩散对象和状态机制。

已阅读的 DaSSP-Net 参考提交：dd78e70e9abd1b3f340d442819927bef8a26c593。重点核对：
- experiments/vipt/deep_all.yaml
- lib/models/vipt/vit_ce_prompt_all.py（若当前参考版本目录不同，以 Git 实际路径为准）
- PatchEmbed_HSI、Prompt_block_New、FusionModule、Jing_conv_task 实际定义、调用链；
- lib/models/layers/attn_blocks.py 的 CEBlock 与候选裁剪；
- ostrack_prompt.py 的构造器、checkpoint 加载与原预测头；
- lib/train/base_functions.py 的原 prompt 参数选择；
- 原数据读取、processing、sampler、transforms、loader、train_script、trainer、测试 tracker 与 evaluation 文件。

以 git ls-files/find/rg 等获得真实路径，读取定义与调用关系，不照搬论文名称推断代码。核对上述实际提交中的命名，如果服务器源码版本不同，记录差异。保留许可与上游版权声明；不得未经许可传播预训练文件。

源码依据：DaSSP-Net 配置使用 MODEL.PRETRAIN_FILE=pretrained_model/ViPT_all.pth.tar；实际 backbone 类型 vit_base_patch16_224_ce_prompt_all，ViT-B/16，12 层、768 hidden dim，原配置 CE_LOC=[3,6,9]、CE_KEEP_RATIO=[0.7,0.7,0.7]、PROMPT.TYPE=vipt_deep、DATATYPE=hsi。参考版本的前向输入分离前三个 FC 通道与后续 HSI 通道，原生 HSI 使用 Conv3d patch embedding 与光谱 prompt，存在域适配。具体实现以读取源码的结果为准。

形成精简 docs/v054_source_alignment.md：参考仓库/commit/真实文件/符号/原行为/迁移行为/差异理由。只记录关键依据，不做耗时的全库逐文件审计，不把文本报告作为训练的重复前置步骤。

## 2. 权重来源与初始化（正式训练硬性条件）

预训练优先使用用户科研服务器中指定的、来源明确且没有 HOT2023 validation 泄漏的 DaSSP-Net ViPT_all 权重。文件名可能是 ViPT_all.tar 或 ViPT_all.pth.tar，不能仅凭文件名认定内容或数据来源。先从现存配置、README、下载说明、训练记录、文件路径获取真实来源，计算 SHA256，并明确：
- checkpoint 产生于何项目、训练阶段、日期/版本（能查则记录）、使用何训练数据与 split；
- 对应的 ViPT 网络变体与配置；
- 初始 checkpoint 和 DaSSP-Net 最终测试 checkpoint 是不同概念；
- 官方 README/文件名本身不足以证明未使用 HOT2023 validation。

不使用任何曾将 HOT2023 validation 或其他与本次测试重叠的目标样本用于参数训练的权重。允许使用仅在 HOT2023 training 上训练的上游骨干，但必须明确披露为目标域预训练/额外训练，区分训练预算和结果可比性。若数据来源无法确认，不启动声称无污染的正式训练，不擅自改用来源未知的 HOT2023 测试模型。可以先完成接口开发、随机张量测试等不涉及正式训练结果的工作，等待用户指定合格权重。

用实际 checkpoint 检查 net/state_dict/model 等键，不猜测格式。只载入真实兼容的 backbone 参数，必要时按实际键处理 module./backbone. 前缀。分别统计：
- 通用空间 patch embedding、pos_embed、12 个 block、norm；
- HSI patch embedding、光谱 prompt、域适配（是否真的存在并成功加载）；
- new/missing/unexpected/shape mismatch（逐键，附参数量与分模块覆盖率）。

禁止一行 strict=False 后输出“成功加载全部预训练权重”。允许经核实的新模块缺失，明确初始化并参与训练。共享 ViT 核心的关键参数若缺失或 shape 不匹配，必须定位原因；位置编码若需调整，用源项目真实的模板/搜索网格适配方法，不能截断或拼接凑形状。所有被加载并声明兼容的权重须经数值抽查（或确定性逐 key 一致性检查）。不加载 DaSSP-Net 的 box_head、旧 optimizer/scheduler/epoch 作为新训练的组成部分。优先安全的 weights-only 加载；仅对来源可信且确需兼容的历史格式使用受控的本地加载。

区分三种情况：
A. HSI ViPT 及域适配均由合格 checkpoint 提供：直接迁移相应真实参数。
B. 仅提供 ViPT 的空间或通用 prompt 权重：仅加载兼容部分；新 HSI 模块必须明确初始化与训练，不得称为“已完成高光谱域预训练”。
C. 来源不明/错误结构/训练测试污染：停止正式训练并说明需提供何权重。

初始训练 IoU 低不能单独证明预训练失败：新定位头、扩散解码器随机初始化，坐标和监督问题、采样噪声都可能导致低 IoU。必须结合加载覆盖、输入输出、梯度与训练曲线诊断。

## 3. 骨干迁移的数据流和必要接口

推荐主线：
原图原生 HSI + 同一帧对应 FC
  -> 统一几何裁剪、resize、同步增强
  -> DaSSP HSI-ViPT 联合模板/搜索编码（包含 FC 与原生 HSI、逐层光谱 prompt、域适配）
  -> 768 维模板/搜索视觉 token 与所需层级特征
  -> KPF4 所需 128 维空间/光谱接口（以当前配置实际维数为准）
  -> 保留 KPF4 原生光谱分组和跨帧 Mamba 路径
  -> 保留 Conditional Diffusion Decoder
  -> 保留定位输出与回映射。

3.1 原生输入与处理
- HOT2023 三域统一训练，不统一填充成 32 通道；VIS16、NIR25、Red-NIR15 以真实数据文件与源码域定义确认。DaSSP 参考输入是 FC 3 通道与 HSI C 通道，拼接数分别为 19、28、18；不是把 32（batch size）误当通道数。
- 如果原数据有对应 FC 文件，则严格按源工程读取、命名和同步方式；如果由 HSI 构造 FC，则按经验证的源项目生成逻辑执行并记录。不可随意复制同一 band 三次替代、独立不一致裁剪、将 FC 和 RGB 真彩混称。
- 复用成熟 HOT 项目真实解码、mosaic 重建/波段顺序和 dtype/归一化规则；不要对已有 reflectance/重建 cube 再重复解码。保持 FC 与 HSI 共同的空间采样坐标、padding、resize、翻转和增强。
- 优先复用参考实现的同域 batch 机制；如当前工程不同域分别 collate，则可用按域同形状 batch 或经过验证的微 batch / 梯度累积，使同一次训练循环覆盖各域且不把不同域混送给只接受标量 norm_mode 的接口。不得用重复 band、人造 32 通道或丢弃样本解决堆叠。域 ID 与 norm_mode 显式核实；参考实现 VIS=0、NIR=1、Red-NIR=2，不得靠文件名猜测。
- HSI 的归一化与 FC normalization 分开验证。输入 layout、dtype、数值区间由真实源码与样本验证，不默认对所有 HSI 使用 ImageNet RGB mean/std。

3.2 复用真实 ViPT 而不是重新发明
- 保留参考 backbone 的 FC patch embedding、原生 HSI Conv3d patch embedding、深层 prompt、融合、域适配和 12 层视觉编码；注意 Conv3d 在参考源码中 HSI 输入 [B,1,C,H,W]，kernel=(3,16,16)、stride=(1,16,16)，无 padding 时谱向切片数 C-2，不是固定 4 个伪彩分组。
- 通过实际 layer 代码核实 token 排序、模板位置与搜索位置编码、Stage tap 的位置及 norm 语义。首版不改写 QRNN/光谱 prompt 机制，不再额外串联一个完整旧 ViT。
- DaSSP 原 CE 会裁掉搜索 token，后续可 scatter 到全网格，但被裁 token 的零填充不代表真实视觉特征。当前 KPF4 的空间响应/扩散条件与 Mamba 需要稠密、顺序准确的网格；首版建议禁用实际 pruning（核对源码支持 ce_keep_rate=1.0 或正确配置所有 keep ratio 为 1），保留兼容 CEBlock 参数结构，不改用真值/检测框引导候选裁剪。验证每层保留完整的搜索 token 和真实特征，而非仅验证最后 shape。
- 128/256 的模板/搜索尺寸、stride=16 时，期望 z=8x8=64、x=16x16=256，joint token [B,320,768]，模板与搜索顺序由真实源码核实。若现有 YAML 不同，按实际尺寸推导，不硬编码 64/256。
- 不迁移 DaSSP 原 CENTER/定位 head；使用 backbone 的真实输出，投影到当前 KPF4 接口，保留现有预测目标。

3.3 与 KPF4 原有光谱分组及 Mamba 接口
- 阅读实际 conditioner、spectral_spatial_adapter、memory assembler、decoder 与 tracker。核对已有 PretrainedJointViT、NativeHierarchicalBandStem、TemplateSpectralGroups、group_prompts、template anchor、group maps、Mamba temporal、template_cache 等真实存在的模块与接口。
- 建议保留原 NativeHierarchicalBandStem 与基于模板的原生光谱分组，因为 KPF4 的 Mamba/decoder 依赖真实的 group_maps、template_groups/group memory。ViPT 替代原 joint ViT 的视觉编码，不能以这两个分支重复运行两个独立完整 ViT。不得将 128 维的已编码 token 当成 DaSSP 的原生 HSI cube。
- 若原有四阶段交互依赖 ViT callback，建议从 ViPT 第 3/6/9/12 个 block（人类从 1 开始计数）获取真实 z/x 层级特征，使用少量受训的 768->D 投影与必要归一化，将其传给原 native group/update 路径，保持模板/搜索网格与光谱组身份。阶段位置须与当前实际结构核对。这是建议的最小单向接口适配，并不声称完整继承旧版双向交互；首版不随意修改 ViPT 的预训练 token 流。若当前真实接口已有更简单、等价的桥接，则优先更少改动。
- 明确需要的原返回字典（例如 feat、template、groups、tokens、h、w、template_hw、next_state、aux、stats）和实际 shape/dtype/mask。每个 group 必须来自真实光谱特征，不用复制同一视觉 token、随机特征或用零值假装完成适配。保留真实图像特征到 Mamba/decoder 的梯度路径。
- 检查新 projection、group maps、template spectral anchor、temporal tokens 的计算及 group 数/维数与 decoder memory assembly 一致；禁止用 reshape 强凑尺寸。
- template cache 仅缓存不会随 search 改变的模板数据/独立编码项，联合 z/x 交互依赖当前搜索帧的特征必须重算，不把一次 joint forward 的模板特征永久缓存成错误条件。
- 仅适配必要的配置、model builder、freeze/optimizer、checkpoint/load/resume、tracker init 与输入接口。若当前代码直接引用旧 conditioner.vit.blocks 或 freeze_early 等，替換为新骨干的真实接口，不留死引用。

## 4. 参数冻结、优化与训练起步

参考 DaSSP 的 prompt tuning 思想，而不是复制只筛选某名字的代码。合理默认：先冻结已经验证加载的常规空间 patch embedding 与 transformer core，训练未加载及需要域适配的 HSI patch/prompt、domain adapter、桥接 projection、原 KPF4 native 光谱分支、Mamba、扩散 decoder、定位 head。所有随机初始化且必须发挥功能的参数不得误冻结。空间特征抽取若需对输入侧 prompt 传递梯度，不可因权重冻结就在整个 backbone 上包 no_grad/detach。

以实际参数对象检查 optimizer：
- 先明确 requires_grad，再构造分组，去重；每个非冻结参数恰好归入一个组；
- 显示模块总参数、可训练参数、冻结参数、实际学习率和 weight decay；
- 每组 lr 以当前稳定配置、DaSSP YAML 为依据，不凭空声称某固定 lr 最好；
- 若后续证据显示冻结核心确实限制域适配，可单独提出释放末几层、低学习率微调的受控调整；本轮不并行启动系列结构消融，也不擅自动态改变正式实验策略。
- 记录实际 AMP、梯度裁剪、warmup/scheduler、随机种子、有效 batch size；以原 R3/真实参考配置定值，不照搬其它数据集的数值。保证新 checkpoint 保存模型、优化器、scheduler、epoch/step、scaler（若有）及有效配置，resume 仅用本次兼容权重；backbone 迁移不是 resume。

## 5. 工程对齐：继续执行此前 R3 非方法层约束

5.1 项目结构与训练入口
- 遵循 CSSTrack/DaSSP/SSTtrack 的实际组织：experiments/ YAML，lib/train/dataset、data（processing、sampler、transforms、loader）、actors、trainers、train_script、base_functions，lib/models，lib/test/evaluation、parameter、tracker、analysis；保留目标仓库现有可靠接口。
- 统一 config 驱动训练与测试。新配置建议命名 experiments/dmhst/hot2023_kpf4_dassp_vipt.yaml，以真实 config schema 适配，旧 YAML 不覆盖。
- SSTtrack_newenv 是指定训练测试环境。首先确认环境和 GPU/磁盘占用、PyTorch/CUDA/Mamba/QRNN 依赖；缺失依赖才安装兼容版本，不盲目升级已工作的全环境、不要 kill 其他任务。
- 训练/测试入口从实际脚本 help 和源码确定，给出可复制的最终命令和真实参数；禁止生成无法执行的命令或使用不存在的路径。

5.2 数据划分、采样、Loader
- HOT2023 training 下所有正常可用训练样本均纳入统一训练范围，不划分独立验证集；validation 仅测试。按所用正式数据版本的实际清单核对各域序列、帧和目标；不得把历史日志的数量硬编码成数据集真值。
- 与参考工程的训练随机帧、模板搜索配对、可见性/有效性和 jitter 逻辑对齐；训练可不连续抽帧，以真值为裁剪参考，保持合理时间范围和因果顺序。推理逐帧，仅以初始 GT 和上一帧预测定位搜索区域；不把训练历史 GT 框输入 Mamba 状态或扩散历史条件，不访问未来帧。
- 所有 training 样本纳入候选池 ≠ 每 epoch 必定访问每一帧。不把随机均衡采样宣称为严格全覆盖；若已有用户指定的全量采样策略，则保留并通过可重复索引/运行中轻量 coverage 证明；确有合法排除时记录原因、数量，不静默丢样本。多域比例、序列与帧重复、有效帧组成应可追踪。
- 保持常规 Dataset -> Sampler -> Processing -> DataLoader，按批读取、增强、裁剪与训练。启动只做目录/清单与少量代表样本检查，正式训练中增量记录。禁止每次训练前全量逐帧 decode、全库 hash、逐帧统计或全量审计；重度检查仅在明确发现异常或用户要求时单独执行，不阻断常规流水线。
- 对不同域的有效 native bands、padding mask、空间 mask、可见性及定位/扩散有效监督掩码进行一致处理。不得把无效样本/填充值纳入误差归一化；不靠补零 band 来规避 shape。
- 同域 batch、随机性、num_workers/pin_memory/prefetch 等兼容实际环境；DDP 若启用需保证 sampler epoch 与 rank 同步、避免悄悄重复/漏样本。

5.3 裁剪、坐标与因果机制
- 核对 bbox 格式（xywh/xyxy/cxcywh）、像素和归一化定义、0/1-based、边界、crop origin、resize factor、padding offset；原图 -> crop -> response grid -> 原图必须成闭环。训练与测试共享一致几何定义。
- 小样本测试覆盖奇偶尺寸、边缘、非方形目标、越界、缩放、FC/HSI 几何同步以及模板/搜索真实 bbox 变换；非整数像素容差必须按实现推导而非凭空设。
- 保留当前 KPF4 扩散对象、schedule、训练 target、损失、NFE 等已确认配置，不随意换成 bbox/trajectory/feature 的另一种扩散。不让推理使用 GT 计算噪声或条件。训练与推理使用一致的目标参数化/坐标/归一化/有效掩码。
- Mamba 状态由此前可见真实视觉特征产生，每个序列初始化清空，跨帧按时间顺序传递；帧内 diffusion steps 共享当帧合法条件，不能把多个 NFE 都当作新时间帧写入状态。保持模型现有显式状态接口、detach/BPTT 约定；不可读取未来搜索帧或其他序列状态。验证改变历史视觉输入会真实改变输出，而不只是传递名义 state 字段。
- 训练 GT 只用于参考允许的裁剪、合法模板初始化及监督，不把历史 GT 序列输入时序网络；推理除首帧初始化外，GT 由独立 evaluator 读取，不可进入 tracker、更新或选择逻辑。
- 不擅自加 anchor/reference box、新可靠性门、置信阈值、额外损失或手工失败回复策略改善指标。

## 6. 最小充分检查，通过即训练

禁止以大型审计项目取代实现，禁止重复运行已有通过且本次无关的测试。完成以下低成本必要验证：
1. 导入/model builder、配置入口、旧版兼容性。
2. 权重 provenance、分模块加载报告与冻结/optimizer 覆盖。
3. 三域各少量真实 train 样本的同步加载、裁剪、batch 及 GPU forward/backward；确认输出维度、全 grid token、损失有限、新 HSI/域适配/桥接/Mamba/decoder 存在预期梯度。非参与当前域的专属参数不要求每个 batch 都有梯度。
4. 坐标映射闭环、异常/padding mask、扩散监督一致性。
5. 两个不同视觉历史的状态响应测试、序列 reset 与多帧推理；检查 Mamba 每帧更新次数和 NFE 的实际含义。
6. 用少量样本/几步训练验证优化、保存与独立加载；如需诊断训练 IoU，可用小 batch 短时过拟合测试定位问题，不能以这种结果充当正式性能。
7. 使用一个或少数短序列验证测试输出与 evaluator 一致，确保首次写盘后训练仍正常。调试不使用 validation 指标反复选结构或超参；测试过程不得更新参数。
8. CUDA/AMP 与实际可用显存、计算耗时（加入 ViPT 的 FC/HSI、dense token 后重新实测）。保证不静默降级为未声明的 CPU/替代 Mamba 或更少 NFE。

无硬错误且权重来源明确后，立即进入正式训练；不要求先跑全数据、全序列试验。若权重缺失/来源不清或接口不正确，只暂停受影响正式步骤并说明 blocker、修复方案，不能虚构启动/完成状态。不存在资源时给出明确可执行命令，而不是宣称已训练。

## 7. 正式训练、逐 epoch 独立测试与评估

- 优先延续当前已确认正常的正式 epoch 数、batch size、NFE 与 optimizer 配置；如现有计划为 30 epochs，则保持，除非用户/实际显存条件需要调整。用户希望可行时 batch size 16；若使用梯度累积，记录真实 micro batch 与 effective batch。模型不同造成的显存变化如实报告。
- 训练使用 HOT2023 training；validation 即测试集，不额外划分，不做 early stopping、不从 validation 选结构、lr/NFE、冻结方案。每轮都测的结果属于测试轨迹，若展示 best epoch，标明 post-hoc test best，不将其宣称无偏独立评估；主要报告预先确定的最后一轮或固定 epoch，并给出全部轮次指标。
- 每完成一个 epoch 原子写入完整 checkpoint（临时名 -> 完整关闭 -> rename）；开启一个独立 watcher/评估进程，按轮次依次评估新 checkpoint，一轮一测。训练 GPU 与测试 GPU 基于实际空闲资源分配；若只有一张卡可用，保证显存安全，排队测试，不因 watcher 干扰训练。日志及时 flush。
- 不重复启动相同评估器，不读取半写文件，不漏 epoch，不重复已成功轮次；失败可恢复，从未完整评估的 epoch 继续；真实状态包括 pending/running/completed/failed，每条记录关联本轮 checkpoint hash/配置。
- OPE：每序列首帧初始化 GT，按时间顺序预测剩余帧，输出完整 frame-aligned xywh 与评估器所需格式；是否纳入首帧或有效帧等与所采用 HOT evaluator 源码一致。AUC、DP@20 使用统一官方/参考项目的阈值、序列聚合、有效帧与边界规则；不能将不同聚合方式混报，不跳过失败序列且声称全覆盖。
- 结果按 epoch、域和整体记录实际完成/期望序列数、帧数、失败清单、AUC、DP@20、速度、NFE、权重路径与 hash。需要时生成成功/精度曲线与逐序列输出。
- 不捏造原图截图中的历史指标；与旧版比较必须同一数据清单、同一 evaluator、同一训练预算或明确预算差异与预训练来源，使用实测数据。

## 8. 日志、复杂度和结果交付

输出目录沿用项目规范，在新 run 隔离：
- resolved YAML、git commit、diff/来源 manifest、环境/ GPU/依赖信息、pretrain load report；
- train.log/TensorBoard 或项目已有 logger：epoch、iter、各 loss、train IoU（注明 head/坐标/有效样本含义）、lr、grad norm（按需）、data time、batch time、FPS/吞吐、显存、各域采样计数；
- checkpoints（完整且可 resume）、test logs、tracking results per sequence、epochs.csv（原子或事务写盘、避免并发覆盖）、状态文件、曲线与最终汇总；
- 复杂度：总/可训练参数、实测峰值显存、端到端 FPS 与 model-only latency（warmup、同步、批量、NFE、模板缓存条件明确）。若使用 FLOPs/MACs profiler 无法统计 selective scan、QRNN、扩散循环等算子，注明未覆盖部分，不冒称精确总量；可补充分模块测量。关闭 CE 后与原项目的计算量可能不同，不引用 DaSSP 原论文 FPS 作为本项目速度。

最后给用户真实总结：
1. 具体修改内容、文件及源码依据、保持不变的模块、不可避免的接口差异。
2. 权重来源/训练数据/覆盖率/冻结统计及未加载组件。
3. 三域读取处理和训练候选池完整性、坐标及因果测试的实际结果。
4. 真实训练/测试命令、进程 PID/GPU（已启动才写）、checkpoint 与日志路径。
5. 最新实际训练和逐轮测试结果及覆盖范围，待完成部分明确列出。
6. 已通过/未通过检查与仍存在的风险；不虚构性能增益、未执行的测试或最终 AUC。

结论：先建立采用真实 DaSSP ViPT 及合格权重的可追溯 HOT2023 主线，完成工程对齐并获取逐 epoch 实测结果，再判断是否需要改变 Mamba 或 Diffusion 方法。此阶段不进行结构消融。
