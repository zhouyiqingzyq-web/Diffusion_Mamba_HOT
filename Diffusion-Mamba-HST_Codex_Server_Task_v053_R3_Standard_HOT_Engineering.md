# Diffusion-Mamba-HST v0.5.3 R3 — 标准 HOT 工程对齐、轻量启动及全链路实证修订

**性质：独立完整 Codex 执行规范；替代此前 v0.5.3 / R2 等提示词，不需要与旧提示词叠加。**  
**任务主旨：方法独立、工程对齐、按批训练、协议统一、结果可比、避免过度工程化。**

## 0. 总目标与优先级

你是负责科研服务器上 Diffusion-Mamba-HST 工程开发与复现的工程师。请实际阅读源码、定位当前正式代码、修改、测试、训练与评估，不要只给方案。以 CSSTrack、SSTtrack、DaSSP-Net、HyperTrack 等真实高光谱目标跟踪项目为参考，将当前项目除模型创新方法外的所有通用科研工程部分尽可能规范为成熟 HOT 跟踪工程的实现逻辑。

本任务不是重构或另造新跟踪模型。现有 KPF4 的 Backbone、原生光谱编码、空谱交互、Mamba、Diffusion Decoder、定位头、扩散对象、状态传播、损失任务定义及推理基本算法保持不变。不新增模块、Adapter、LoRA、新损失、Reference Box/Anchor、可靠性门控、启发式恢复，不进行模型消融或结构比较。已被真实测试证实的现有实现错误可以最小修复，必须说明其影响。预训练来源和冻结范围不随意变化；必要的非方法初始化/学习率/优化器行为修订按第6章办理。方法改造需求单独报告，后续再做。

用户已经明确的实验协议高于参考项目默认值：

- HOT2023 training 目录全部合法训练样本；validation 目录完整逐序列测试（OPE），不另划分验证集，不做 trainval，不把 validation 用于统计训练归一化、调参、早停或训练；逐轮测试是固定协议下的观测，不是调优验证集。
- 保持 Red-NIR/VIS/NIR 原生 15/16/25 波段（核验实际传感器格式），同域 Batch 统一训练；禁止固定补齐至25或32光谱通道。空间 padding 与时间 padding 可保留，但 mask 与原生输入语义必须正确。
- 非连续有序训练搜索帧允许围绕 GT 裁剪和增强；训练时传播跨帧视觉特征，不输入历史 GT 作为时序条件。测试首帧初始化后根据上一预测裁剪，后续 GT 仅 evaluator 使用。
- 统一 SSTtrack_newenv，缺失依赖按实际版本兼容情况安装；不擅自重建已有能运行的环境或影响其他实验。
- 每个 epoch 保存完整权重，独立评估进程按轮测试 validation；保持当前真实正式训练轮次/模型 NFE，已知历史 KPF4 配置为30 epochs、NFE4、seed0，须从最新实际配置重新确认。
- **常规启动不再全量审计、全量解码预读、全量哈希、全量 sampler dry sweep、重复双 GPU 预检，不人为制造阻塞。采用标准 Dataset → Sampler → DataLoader → Processing → Actor → Trainer 按批真实训练。** 必要轻量检查融入真实训练和测试。既有审计是按需独立工具，不删除、伪造或强制每次重跑。新数据/解码变化或明确异常时才进行针对性审计。
- 不停止、抢占或覆盖已有训练/测试；独立版本、配置、输出目录；不擅自删除实验、数据、权重或向外部上传科研内容。用户本次未要求自动推送 GitHub。
- 凡需实际数据/GPU而当前环境缺失的项目标 BLOCKED；代码审查、CPU 单测、命令、修改记录继续完成。不能用预期值或历史成绩冒充当前实测。

## 1. 定位当前工程与参考源码（一次性、轻量、针对修改）

### 1.1 当前代码来源和已知快照

用户仓库：https://github.com/zhouyiqingzyq-web/Diffusion_Mamba_HOT.git

此前已实际读取的公开/授权快照：commit 8faedebf85dd9ffbac8e552669d4f472497e51f2；仓库内路径 Diffusion-Mamba-HST_v0.5.2-work/Diffusion-Mamba-HST/。这是历史审查依据而非要求回退；先检查服务器真实工作树、HEAD、已有未提交修改、实际运行 CLI、配置、权重和日志。若最新版已经修复以下问题，不重复改造。

实际核对过的入口包括：

- lib/config/config.py、configs/base.yaml、experiments/dmhst/hot2023/kpf4.yaml 和 kpf4_v052.yaml；后者覆盖 Batch Size8、梯度累计2、max_bands25 等字段。max_bands 若只限制合法输入范围，不等于光谱补齐。
- lib/data/hsi_reader.py、manifest.py、protocol.py；lib/train/data/kpf4_dataset.py、kpf4_sampler.py、kpf4_processing.py、augmentation.py。
- lib/models/dmhst/backbones/pretrained_vit.py、spectral_spatial_adapter.py、lib/models/dmhst/tracker.py；lib/train/actors/kpf4.py、lib/utils/box_ops.py。
- lib/train/base_functions.py、run_training.py、train_script.py、trainers/base_trainer.py、trainers/tracker_trainer.py。
- tracking/train.py、tracking/test.py、tracking/analysis_results.py、tracking/profile.py；lib/test/tracker/dmhst.py、lib/test/evaluation/runner.py、metrics.py、lib/test/analysis/plot_results.py、profile.py。
- scripts/train_and_watch.py、watch_epochs.py、summarize.py、select_checkpoint.py、audit_v052_pairs.py、verify_v052_ledger.py、dry_sweep_v052_loader.py。
- README.md、pyproject.toml、requirements.txt、tests、历史运行文档和日志。

当前快照中已经观察到的具体事实与风险：

1. scripts/train_and_watch.py 的默认 variant=KP3、batch-size=4、workers=4；其实际配置加载及子进程命令显式传参，可能覆盖 YAML。lib/train/run_training.py 默认 KP3；lib/config/config.py 自身支持配置合并、校验。必须核对正式历史命令是否已显式覆盖，不直接断言历史训练用错配置。
2. supervisor 当前调用 verify_protocol、KPF4 要求 pair_audit_dir 并执行 verify_v052_ledger，且训练、测试设备各执行一次 preflight；其他变体还有完整哈希/解码审计路径。应取消常规启动中重复全量操作，保留按需工具和已有报告身份。
3. README 主标题仍为 v0.4.1，pyproject version=0.4.7，当前仓库快照为 v0.5.2。README 混有旧 DEV/test、消融与旧入口说明。统一当前版本的 Quick Start，归档历史说明。
4. requirements/pyproject 原有 torch、numpy、PyYAML、Pillow、scipy、tifffile；实际 BaseTrainer 使用 TensorBoard SummaryWriter，plot_results.py 使用 matplotlib。检查实际依赖并补足；Mamba/causal-conv1d 必须与现有 CUDA/PyTorch 匹配。
5. 已有原子不可覆盖 checkpoint、last.pt、epoch ledger、双指标、逐帧及原始预测、标准结果文本、TensorBoard、每轮 watcher、曲线 PDF/PNG；不要重写这些已正确功能。
6. scripts/summarize.py 此前使用 (variant,nfe,seed) 聚合并拒绝重复 key；不同配置或 run 的同 variant/nfe/seed 应明确区分，不能混为同次实验。
7. plot_results.py 目前主要绘制单 run 总体/分域曲线；profile.py 声明其固定合成输入，不能将模型统计冒充真实视频端到端统计。runner.py 的 FPS 计时实际是否包含 decode_paired 需以 tracker 调用核对。
8. KPF4 终端 IoU 默认 iou_final_argmax，是随机 t/epsilon 训练定位的累计均值；另有 iou_base_argmax。ViT 前8 Block、patch/CLS/pos 冻结，后4 Block 微调；已有四阶段双向空谱注入。train_script.py 采用 3 epoch step-based warmup 再 cosine。低初始 IoU 未能证明域适配失败。
9. 历史 v0.5.2 epoch1 AUC 26.82%、DP20 43.98%；分域曾为 VIS19.62/33.70、NIR43.18/67.73、Red-NIR12.31/22.17（%）；当时 87序列、28,330帧。历史样本清单曾有 109训练序列、33,329合法 terminal anchors、4167 microbatches 等；这些不是本轮实测/硬编码验收值。按真实数据核实。

### 1.2 优先参考的真实外部工程

| 项目 | 固定参考版本与路径 | 优先借鉴 |
|---|---|---|
| CSSTrack https://github.com/hscv/CSSTrack.git | 00cccaa336183fc4a909e106b3000d5954d9e017；CSSTrack-HOT2020/ | lib/train/data/{processing,processing_utils,sampler,transforms,loader}.py，dataset/hsi3d.py，base_functions/trainers、tracking/train.py/test_epoch.py/analysis_results.py/vis_results.py/profile_model.py，lib/test/parameter/csstrack.py 和 evaluation/analysis、experiments/csstrack/CSSTrack-ep30-s256.yaml |
| SSTtrack https://github.com/YZCU/SSTtrack | 3e001ba405cc1f32c4f08f013d69452a16f0d792 | lib/train/dataset/{hsi,read_hsi_script}.py，sampling/processing/loader，tracking/{train,test,eval}.py，lib/test/evaluation/read_hsi_script_test.py，experiments/ssttrack/ssttrack-ep150-full-256.yaml |
| DaSSP-Net https://github.com/hscv/DaSSP-Net | dd78e70e9abd1b3f340d442819927bef8a26c593 | lib/train/dataset/hsi3d.py、processing/sampler/base_functions、experiments/vipt/deep_all.yaml、tracking/create_default_local_file.py、tracking/test_hsi_mgpus_all.py；同 HOT2023 原生波段、伪彩色、多域、权重与路径配置 |
| HyperTrack https://github.com/supertyd/HyperTrack | dfec0fbb02a0435a3620daf390a27c8a3739cbfc | lib/train/dataset/whisper.py、base_functions.py、processing/sampler、lib/test/parameter/hypertrack_vis.py 等分域配置、lib/test/evaluation/whisperdataset.py、tracking/analysis_results.py/profile_model.py、experiments/hypertrack_vis/baseline.yaml |

花括号是同目录文件简写，非真实路径；Codex 先用 git/tree/rg 查找实际定义。上述参考工程的目录、部分入口及配置已查实，不等于所有函数都已验证。HyperTrack Whisper 分域与本工程 HOT2023 统一训练有区别；SSTtrack 公布 YAML 含 RGB 数据集与验证条目；CSSTrack HOT2020/IMEC25 与 DaSSP-Net HOT2023 不完全相同。优先同数据集同传感器行为，区别算法和工程；检查许可证、允许参考行为而非盲目复制不兼容源码。其他 HOT 或 Diffusion/Mamba 项目只在确有对应功能需求且可获得真实源码时参考，不做无止境检索。

只对本轮改动涉及的调用路径建立一份简明 source_alignment.tsv/markdown：参考仓库、commit、路径/函数、当前行为、差异、决策、实际验证。未获取标 UNKNOWN，不伪造行号。已等价直接保留；不为审计而审计。

## 2. 项目组织、环境、配置、入口及版本

以成熟 HOT 工程的职责划分为准，而非强行复制目录、重命名稳定 API。当前项目已有 tracking/train.py, test.py, analysis_results.py, profile.py，统一复用。建议目标职责：

~~~
experiments/dmhst/hot2023/      # 当前正式 YAML
lib/config/                    # 唯一 resolved config 逻辑
lib/data/                      # 共享 HSI/FC reader, manifest
lib/train/dataset/             # 如确有需要，薄 dataset 注册/接口；复用已有 dataset 实现
lib/train/data/                # processing, sampler, collate, augment
lib/train/actors/              # 已有模型任务监督
lib/train/trainers/            # loop, metrics, checkpoint
lib/models/                    # 原 KPF4 方法
lib/test/parameter/            # 如确有需要，薄参数解析；不复制 config
lib/test/tracker/
lib/test/evaluation/
lib/test/analysis/
tracking/                      # train/test/analysis/profile, 可按需补 vis
scripts/                       # watcher、launch、opt-in diagnostics
tests/
docs/                          # 简明当前说明与历史索引
pretrained_models/             # 可配路径，不复制大文件
output/                        # run 独立
~~~

若已有相同职责保留现有路径，必要时薄兼容层转调原函数。不得多套 train/test、dataset、crop 或 metrics 同时生效。不为凑目录空建文件、不重写已正确模块。HOT2023 先跑稳；HOT2020/2024/IMEC 等只有真正需要且可获取时再接入，保留易扩展接口，不提前虚构数据集类、属性和配置。

1. 统一正式实验 YAML 的优先级：默认→指定 experiment→明确 server override→用户显式 CLI。variant 从 YAML 明确解析或要求用户明确给出，CLI default=None 继承 YAML；避免旧 KP3/B4/worker 默认覆盖 KPF4/B8。实际显示 resolved_config、每项来源。校验未知 key、类型、未消费项、关键模型/数据配置；训练、supervisor、watcher、测试一致。测试直接读取权重中所保存的 config，任何评估 override（NFE、seed 等）显式记录；不同权重路径和身份不能混。
2. 使用 SSTtrack_newenv；检查 Python/PyTorch/CUDA、native Mamba/causal-conv1d、TensorBoard、matplotlib、数据解码依赖。仅缺失项按兼容性安装，记录 conda/pip 版本、设备和关键 torch CUDA 版本，避免升级其他科研任务。基础/可选 GPU 扩展/绘图依赖明确区分。若默认必须输出 plots/TensorBoard，相关依赖必须可用或明确适配。
3. 参照 DaSSP-Net local 配置脚本管理服务器路径：数据 root、manifest、预训练文件、output、GPU 由 YAML/local/env/CLI 输入，从实际服务器发现，不硬编码用户私有目录，不覆盖其他工程 local.py。不把私有日志/数据放公共路径。可从任意 cwd 或项目根使用已支持入口；保留历史 CLI 兼容。
4. README 改为当前版本单一 Quick Start：环境→数据路径/manifest→权重→训练→独立测试→评估/绘图→恢复→profile。历史 README/方案留索引；pyproject/package version 与发布版一致，校验使用源码目录和必要时安装后的 YAML 资源定位。清除当前流程对历史 DEV/test、run_matrix、ablation 命令的默认依赖，不删除历史实验工具，不误导。
5. 根据真实现有 CLI 给出一条正常训练命令、一条 train+watch 联动命令、一条指定权重评估、复评、恢复、日志查看及 profile 命令。示例仅在实际 --help/config 解析测试后写入 README。不要编造命令、PID、服务器路径或移植他人硬编码路径。

## 3. 轻量启动 + 标准按需数据加载（本轮关键修订，替代旧强制全量审计）

### 3.1 启动只做必要低开销检查

正常训练不应是“全量审计→全量 dry sweep→多次 GPU 预检→训练”。采用：

~~~
检查配置、路径、manifest 元数据、已有权重和设备可用性
→ 构造 Dataset / DomainBatchSampler / DataLoader
→ 按需读取当前 batch 的 HSI、FC、标注
→ Processing / crop / augment
→ Actor forward/loss / backward / optimizer
→ Epoch coverage + checkpoint
→ 独立 validation OPE / metrics
~~~

- 初始化只读取必要目录/列表/标注和样本索引，允许轻量 manifest 构建/核验（文件名、帧索引、split、标注计数），不提前解码全部图像，不按每次运行重复 SHA256 全库，不跑完整 loader dry sweep。
- 检查 train_script.py、scripts/train_and_watch.py 及协议验证调用链中的 pair_audit_dir 强制依赖、verify_v052_ledger、重复 verify_protocol/verify_training_view 和独立 preflight。将昂贵阶段移出普通启动与恢复路径；已有合法 pair report、manifest 及 decoder identity 匹配时复用。仅检查 report 身份与已知变化，不重新遍历全量原始数据。不要将未完成/无报告的 full audit 伪造为完成。
- 对新数据、新传感器解码、疑似配对错误、异常路径或用户明确要求，提供独立可运行的 targeted/full audit 模式。缺乏全量审计证据不等同已证实所有配对；仅在确有具体风险（例如无法确定 raw/FC帧对应、GT/split身份冲突、读取变化）时做必要针对性验证再训练，不能为“有报告才训练”制造重复计算。未验证的范围在日志诚实标注。保留旧 audit 脚本、报告，不修改历史证据。
- 同一数据、相同解码配置/源码、相同训练版本的再次启动或 resume 无须重复全库审计。对元数据发生变化的样本/序列按需检查；不要宣称通过尺寸和文件名就证明所有图像完全配准。
- Device/CUDA/Mamba 最小可用性检查要快。三域真实张量、forward/backward/grad、optimizer update 在真实训练的各域首次出现时验证并记录；推理首次真实帧验证。不要为每个 epoch 额外加载全量数据或重新构造模型。代码改动后的坐标/因果/loss 等确定性单元测试是必要开发验证，但不成为每次正式启动的重复昂贵步骤。

### 3.2 Dataset/Reader/Processing 契约

对照 SSTtrack 的 HSI reader、CSSTrack 与 DaSSP 的 dataset/processing、HyperTrack 分域接口。优先修现有 lib/data/hsi_reader.py 和 KPF4 dataset/sampler/processing，不另造一套。

- 正确区分传感器 raw mosaic/已解码 cube/FC，真实传感器波段顺序、通道、波长 metadata、H/W/C、dtype、端序、量化位深；原生15/16/25按域交给现有 adapter。FC 按真实来源同步读取，RGB/BGR 转换一次，不能以通道数/文件名近似替代真实配准。统一训练及推理基础解码函数。
- 训练样本自 __getitem__ 或已有等价入口按需解码当前模板/搜索，不在 dataset __init__ 全量解码。固定数据集索引可保留；缓存仅在 key 包含实际源文件和解码版本、不会冻结随机增强或跨 split 时使用。避免重复读同一 clip 内相同图像，但不得变更采样语义。
- 原始帧文件 natural sort，明确0/1起始、GT行对应关系，缺帧/长度/重复标识显式检查，确保 split containment；已知历史审计可能有同图不同目标（此前记录71项，实际再核），不能据此擅自删合法数据或宣称完全无重复。以数据集官方 split 和证据解释。
- 轻量运行时检查 shape、通道、有限值、标注、frame identity、同域 collate、有效 mask；加载异常输出 domain/seq/frame/raw与FC路径/原因。不能静默丢弃、随机替代样本或复制一帧掩盖坏数据；真正不可训练样本必须有明确名单和用户认可。
- 固定1023 除数等依当前传感器 bit-depth/Q范围验证。参考 SSTtrack cube 归一化及 CSSTrack/DaSSP per-band/FC 处理，不能未经验证 uint8 化或把所有原生 HSI 套 ImageNet 三通道统计。必要真实训练样本分域统计，训练数据只用 training。FC 采用与实际预训练契约一致的输入范围。训练增强和测试基础变换之间存在明确区别。
- 共同几何裁剪/resize/flip 必须作用于匹配的 HSI、FC、bbox、spatial mask。数据增强不要默认把 RGB color jitter 用于所有高光谱原生波段；保留已有合理实现，修已证实失配。输出真实少量代表性 crop overlay 和 shape 表即可，不重复全库可视化。

### 3.3 全量采样在真实 Epoch 中验证

坚持 DomainBatchSampler 同域 Batch、全部合法 terminal anchor 恰好一次、无 replacement、尾 batch 不丢。不能将参考 projects 的固定 samples_per_epoch、随机重采样、drop_last=True、DDP padding 重复采样直接移植，以免破坏用户全量训练。

区分物理帧数、序列数、合法 terminal anchor 数、模板/历史搜索曝光量、有效监督帧数和 optimizer 实际消费数。历史109序列/33329 anchors等只是参考，按真实索引重算。保持当前采样真实语义；模板/历史/当前搜索帧有序且无未来泄漏；时间 padding 不更新状态/参与监督，合法非连续采样不强制严格连续帧号。因果学习不能输入历史 GT。对在同一个 clip 内重复的合法索引明确其用途。

在正常训练中直接利用已有 sample_id/anchor ledger 记录 loaded/forwarded/optimizer-consumed、缺失/重复、各域数量、tail、clip length、gap、target_outside、有效样本、step。统计是实际 epoch 结束后的结果，不额外跑全量 DataLoader。可用轻量 sampler 索引计划验证覆盖（不读图像），必要单元测试验证 sampler tail/resume。对于 AMP 跳步，明确是否实际消费且更新；不得把 skipped 标为实际成功更新。单卡优先；多卡只有已确认有需要和资源时适配，同步、rank 合并和覆盖证据明确。

## 4. 几何、标签、因果及损失契约（工程纠错，非方法改造）

### 4.1 原图—搜索区域—响应图—预测框闭环

重点对照参考项目 sample_target、transform_image_to_crop、processing、tracker map_box_back 的实际数学定义。当前连续 grid_sample 可能与参考整数裁剪/OpenCV resize 的坐标约定不同；不能在一侧照抄 (crop_sz-1)/2 或硬编码 stride。建立/复用同一 CropTransform 契约：原图 H/W、实际 left/top、L 或 width/height、resize、pixel center、align_corners、padding、flip。只转换一次 xywh/cxcywh/xyxy，训练 response GT、diffusion target 与正式推理解码共用定义。

确定性 golden case：若当前定义 x'=(x-left)/L，crop left100/top50/L320，原图 GT xywh=(193,133,40,20)，则归一化 cxcywh=(0.353125,0.290625,0.125,0.0625)；16×16 cell center 定义下 row4/col5/index69，cell-unit offset=(0.15,0.15)，size 2*w-1=(-0.75,-0.875)。用实际函数验证；如果实际约定不同，证明其对应值，不强改数学契约。

修改坐标函数时执行快速确定性测试：非方形网格、奇偶尺寸、非整数中心、极小目标、四边 padding、边界 center、flip、无有效像素、response flatten、正逆映射、像素 ramp 与 GT 对齐，随机大量框（可在内存一次 vectorized，无需扫描真实图像）。已有合格单测复用；报告最大误差及失败例，不能以手写另一套代码代替实际函数。
此前 kpf4_processing.py 的几何 flags 可能在 flip 前计算、flip 后边界有效性需要复核；spatial_padding 返回但 actor 可能未用，检查全 padding crop、部分 padding 及 supervised response 逻辑。所有几何变换完成后再计算实际有效性。全 padding 则合法地有界重试同 anchor 或显式 invalid/fail，不静默换样本，不增加 attention gate。定位 head decode 及 clamp 必须核实，不能借 clamp 隐藏映射错误。

### 4.2 因果 Mamba、扩散及监督

确认真实 state 传递为视觉特征，解释空间/光谱 scan 与跨帧 scan，不把单帧 Mamba 误称为时序。训练和推理复用状态语义；样本/序列 reset、domain 隔离、padding 不推进、DDIM de-noising NFE4 不重复推进同一视觉帧状态。用固定 tensor/noise 验证替换未来视觉不影响已输出状态、修改不参与 crop/合法监督的历史 GT metadata 不影响视觉 condition、改变历史视觉导致可观测状态/梯度变化。无实际证明不要宣称“学会跨帧”；不加历史框条件、新时序模块、可靠性门。

核对真实 KPF4 residual x0、base+final、timestep schedule、训练 q_sample/目标、DDIM x0/eps/v 参数化、可表示性、最终 argmax/offset/size 的一致性。此前观察 75% uniform + 25% NFE4 grid，若是当前既有设计保持。用固定噪声、oracle denoiser 和真实 head 解码验证数学契约。

确认 frame_valid/temporal_valid、annotation_valid/visible、center_in_crop、geom_representable、spatial padding 等语义。不可把“存在的真实帧”直接当“可表示定位目标”。base/final/heatmap/diffusion 的不同 mask 必须有对应理由。lib/utils/box_ops.py 的 masked_mean 若仍用 x*mask，检查 NaN*0、零有效分母；无效 target 先安全化再做 IoU/log/除法，显式掩码，有效项非有限 fail。loss reduction 与梯度累计按实际 valid 数量或原约定的 clip 权重一致；固定样本固定噪声测试 full/tail microbatch parity，避免不等数量均值混合。不要更改任务损失权重或通过 mask 删除困难合法样本。

## 5. 训练系统、预训练适配、初期低 IoU 与日志

### 5.1 优化器与预训练源码对应

参考项目权重加载和 optimizer group 设计，不假定通用 MAE 权重等同成熟跟踪器。核对 pretrain checkpoint 文件与 hash、真实来源/训练数据（禁止 HOT2023 validation 污染）、tensor mapping/shape、实际加载比例、位置编码、冻结参数、requires_grad、optimizer membership、学习率与权重衰减、实际更新。保持原合规 checkpoint 和冻结策略（已知 ViT patch/CLS/pos、前8层冻结、后4层微调，当前四阶段 spatial_spectral, stage_in, stage_out 已存在）。不能静默 strict=False 处理不匹配权重；检查已冻结层是否仍允许 adapter 输入梯度回传，不能错误 no_grad/detach。

训练初期 IoU 极低只是待排查信号。必须区分 Base 定位能力、Final 扩散修正、数据/坐标/监督和预训练分布。利用正常训练前若干个真实 batch、各域首次出现及固定少量 training 样本进行低成本诊断（不是独立消融或 validation 调参）：

- 记录 iou_base_argmax、iou_final_argmax、真实 geom-valid 分母、两者同样本差值；固定 t/noise diagnostic、已有真实 NFE4 推理路径 IoU（只在必要时，独立少量样本，不每 batch 多次推理）。明确训练 GT-jitter crop 内定位与 OPE 闭环不同。
- 记录实际 layer/注入前后 RMS、stage_in/out 残差相对尺度、响应 clamp/饱和率、有效监督、梯度和初次参数更新，区分各域。深度 hook/trace 默认关闭，只在短窗口或专项诊断启用。
- Base 好而 Final 低优先看 diffusion residual/监督/读出；两者均低检查数据坐标、预训练适配和定位头；参数更新太小查 warmup；训练定位好而 OPE 低查闭环搜索、时序和泛化。不得无证据断言低 IoU 是域失配。
- 如证明确有现有残差注入幅度、初始化或数值问题，允许最小修复现有投影/归一化/参数分组，验证梯度仍可学习。不能所有 adapter 权重同时置零、不能额外新增逐层 Adapter、LoRA 或改变 Backbone 层冻结；这些属于下一阶段方法探索。

### 5.2 日志与训练数值

借鉴 CSSTrack ltr_trainer 的 [train: epoch,batch/total] 风格，已有 logger 直接扩展。正式训练输出：

~~~
[train: epoch,batch/total] FPS:... ClipFPS:... DataTime:...
ForwardTime:... BackwardTime:... TotalTime:... ETA:...
Loss/total:... Loss/base:... Loss/final:...
Loss/giou:... Loss/l1:... Loss/location:... Loss/diff:...
IoU/base:... IoU/final:... IoU/window:...
LR/new:... LR/vit:...
~~~

以上仅字段格式，不填假值。分开累计 epoch mean 和窗口 mean；按有效帧/实际监督分母统计每个 IoU/loss，在分域日志中记录数量而不是平均任意 Batch mean。已有 train_steps.jsonl/train_epochs.csv/TensorBoard 兼容扩展，保持 stdout 简明、日志开销小；不每步保存大规模特征，不频繁全 GPU 同步。异常应记录真实上下文。记录时长、grad norm pre/post clip（可采样）、实际 step/LR/AMP skipped、覆盖、显存、checkpoint identity。默认本地 TensorBoard，禁未经允许外部日志上传。

## 6. 训练配方的对齐与取舍（非方法参数，不盲拷贝）

以下是已核查参考 YAML 字面值，具体单位和实际 processing 仍需核查：

| 字段 | CSSTrack HOT2020 | SSTtrack 公布配置 | DaSSP-Net HOT2023 | HyperTrack VIS/Whisper | 当前 KPF4 |
|---|---|---|---|---|---|
| template/search size |128/256|128/256|128/256|128/288|128/256|
| template/search factor |2/4|2/4|2/4|2/4.5|2/4|
| search center/scale jitter |3.5/0.5|3.5/0.5|3/0.25|4.5/0.5|3/0.25|
| AdamW base LR |1e-4|4e-4|8e-5|1e-5|1e-4|
| backbone multiplier |0.1|0.1|0.1|0.1|0.1|
| weight decay |1e-4|1e-4|1e-4|1e-4|1e-4|
| grad clip |0.1|0.1|0.1|0.1|1.0|
| schedule |Step @24/30|Step @120/150|Step @16/20|Step @90/100|3 epoch warmup + cosine|
| batch |16|8|YAML1，注释内部32|8|v052 override 8/accum2|

DaSSP-Net YAML 的32是 batch 概念，不是光谱通道。参考 SEARCH.NUMBER、samples_per_epoch、MAX_SAMPLE_INTERVAL、在线更新、额外 VAL 不可直接复制；用户要求的训练样本覆盖和当前 Mamba 因果语义优先。

默认保留已有效 recipe；实际检查新旧模块参数分组、梯度累计、AMP unscale→clip→step、尾段、scheduler step 单位及 skipped-step 行为。对当前3轮预热，历史4167 microbatches、accum2约2084 optimizer steps/epoch，6252步预热；首步基础学习率推算1.6e-8，ViT后4层约1.6e-9，实际值以 optimizer log 为准。若真实训练确认更新过慢，经短程 training-only 数值检查后可配置较短 step-based warmup（候选500–1000 optimizer steps，非硬性最佳值）或参考 Step 调度（30轮可参考24轮降0.1）；不能盲改或用 validation 选。梯度 clip 0.1 vs 1.0 比较实际梯度范数、clip频率和更新量；参考共同值并不意味必然有效。避免同时更换权重、初始化、LR、调度、损失和采样导致原因不可解释。

依据实证决定单一固定正式 recipe，记录 old/new YAML 和简明理由；纯等价/日志改动不重训。训练行为改变使用独立新 run 从合规预训练初始化；不能改旧 checkpoint scheduler 伪装成继续训练。无证据保留原设置，不安排网格搜索、多组正式消融。保留原30轮、NFE4、模型损失设计和方法语义。

## 7. Checkpoint、恢复、训练与测试自动化

现有 BaseTrainer immutable epoch 保存、last.pt、原子发布、watcher 状态及 .complete.json 是优点，保留并简化。

- 每 epoch 保存完整 model/optimizer/scheduler/scaler、global optimizer step、epoch/seed、config、manifest、prior/code identity、必要 RNG/sampler 状态；原子发布、禁止覆盖，确保 watcher 不读半成品。检查现有 epoch seed 重建逻辑是否足以重现 epoch 边界恢复；只在需要中间步恢复时扩展，不强制新增复杂功能。
- 当前 save_checkpoint 会保存 epoch tmp、重新读验证、另写 last.pt，后续还有 hash 等磁盘 I/O。实测保存耗时及读写量后，若重复明显，可让 last 通过指向已验证、不可变 epoch 文件的安全兼容机制或元数据引用管理，需验证实际旧入口、跨文件系统与恢复兼容性。不要为了速度取消原子发布、完整性/身份保护；不改旧文件，不并发覆盖 last。能保持现状且耗时不显著则不额外改造。
- 独立 watcher 每轮对应唯一 checkpoint+run/config/manifest/source/seed/NFE/protocol identity；含 incomplete/failed/running/completed 状态、重启幂等、日志与重试策略；不重复测试已完整且身份一致的权重，不将部分序列当完整指标。训练和测试资源独立（有空闲两卡可 train GPU0/test GPU1，实际用空闲卡），资源不足使用顺序队列，绝不抢占现有进程或其他用户。只可正常管理本 launcher 自己启动的子进程。
- 不因 test 进程失败删除或污染权重，不因性能低自动停训；试错和重复 test 不可用于超参选型。每轮完整评估，test 不读取所有训练样本，不为每个 epoch 重跑 audit/preflight。
- 当前权重可能有 source digest strict 校验。历史 checkpoint 复评需要匹配的旧源码快照，保持 digest 验证不禁用；新版本 checkpoint 拥有自己 identity。只修指标解析/画图时优先复用真实旧预测而非加载新 tracker 或重训。

## 8. 正式测试、指标、结果输出与领域兼容

### 8.1 OPE 与多域

首帧 GT 初始化 template/状态 → 后续仅输入当前原生 HSI/FC 和上一预测形成 search → 已有模型 → map back → 保存原图 xywh → 下一帧。GT 只在 evaluator 使用，不能中途 GT reset、历史框真值、未来图像或按 GT 评分调整预测。NFE4 保持，逐序列固定 seed、状态 reset、序列完整性核验。每个 validation 序列都要处理，出现读取/预测错误标失败/不完整，不跳过/复制伪造预测。可在诊断中用少量 training GT crop 样本检查单步定位，但绝不是正式测试。

### 8.2 指标语义

现有 lib/test/evaluation/metrics.py / runner.py 已设主指标（连续 xywh，按合法帧，可排除 init、sequence mean 为主）与 OSTrack/HOT2023-compatible 指标（含边界像素/首帧/invalid 分母等）及 frame-weighted secondary。验证实际参考 evaluator（CSSTrack/SSTtrack extract_results 等）和官方 HOT 工具（如确实获取）。明确序列集合、init/invalid、IoU定义、阈值比较符、曲线积分或离散平均、DP@20 pixel、frame vs sequence 权重。使用同批真实预测离线计算，历史口径保留、不能择优报告；在官方验证之前只能称 reference-compatible，不能虚称官方。

测试 perfect prediction、固定平移、相切、一像素框、invalid/absent、首帧、不同长度序列等 golden cases。按真实 manifest 重算测试序列/帧数。此前87序列/28330帧是核验参考，不写死分母。不能对不完整 epoch 出正式 AUC/DP。

### 8.3 结果记录、分析与图表

当前 runner 已有 per-sequence predictions CSV、tracking_results/<domain>/<seq>.txt、time、frame_metrics、metrics.json、protocol.json、domain_metrics/sequence_metrics/curves.csv、PDF/PNG。优先扩展已有工具：

- 每轮真实整体及 VIS/Red-NIR/NIR AUC、DP@20、计数；两套指标清楚命名、主要/次要口径一致。汇总 epochs.csv、train metrics、run_id、checkpoint hash、配置、NFE、FPS及状态。
- 记录每帧 xywh、frame_id、时延、IoU/中心误差、有效性；不能把同名不同域序列混淆；结果文件行数、实际帧顺序、单位和分隔符正确。与参考项目常见 txt 格式兼容。
- 现有 scripts.summarize 的 (variant,nfe,seed) 不足以区分不同实验配方；引入明确 run_id/config identity，筛选时校验 protocol 和序列集合，避免不同版本、同种子或口径混合。不开新 checkpoint selector；固定预先声明的 epoch/协议，逐轮如实报告。
- 参考 CSSTrack/SSTtrack trackerlist、analysis_results/plot_results，完善离线多方法对比功能（读取真实外部预测和用户指定数据），不重新训练/运行全部方法。评估与绘图独立，可复算成功、精度、如真实需要则 norm precision；输出真实曲线数组、论文级 PDF/PNG/表格。没有外部预测就不伪造对比结果。属性分析仅在有真实官方属性标注时实现/运行，不自行编造 challenge label。
- 以 CSSTrack vis_results.py/video_demo.py 为参考，在复用已有 prediction/frame_metrics 情况下补轻量可视化接口：原图/FC、GT与Pred、search crop、response（已有真实输出或可选 debug trace）、首次失跟与漂移、逐帧图片/视频、多方法框。默认不保存所有帧，指定 seq/frame 诊断；GT 只能用于绘图/评分，不能修改 tracker 输出。不为正式训练常规启动增加昂贵可视化任务。
- 补充结果导出与 runbook 时不强制引入新大型框架、Web 服务、数据库、实验管理平台。一个本地 Python 入口足矣。

## 9. 性能及复杂度（按需，不阻塞训练）

参考 CSSTrack、HyperTrack profile_model；当前 profile.py 已支持合成输入、缓存和部分 FLOPs。保留其数学口径，并完善：

- Params total/trainable，真实输入域和模板/搜索尺寸，batch1、NFE、device、精度、warmup。
- 实际 model-only forward FPS 与真实视频 end-to-end FPS 分开；核查此前 track_sequence 将 decode_paired 作为 track_paired 调用参数，计时起点可能在解码之后。CPU wall clock/CUDA event 合理同步，报告 raw/FC IO/decode、preprocessing/crop、model、postprocessing，初始化是否计入，序列化/评估不混入。旧 FPS 不悄悄改标签。
- 报告峰值显存、实际 decoder calls；MACs/FLOPs 若 Mamba 自定义算子覆盖不全则标 partial，不给虚假总量。
- 优先训练真实加载性能，按实际瓶颈考虑 num_workers/pin_memory/prefetch/persistent workers 等；保持 worker seed、epoch、采样语义和内存/显存安全。缓存/AMP/compile 仅在现有 Mamba 兼容且行为经验证时启用，不为提速擅自改变精度或丢样本。
- 真实 profiling 和视频可视化都是可选命令，与常规训练启动独立，避免额外消耗正常科研资源。

## 10. 实施顺序、最小充分验收及正式运行

本任务重质量与速度，不将交付变为大规模重复审计。按优先级执行：

P0 必须先处理：实际 CLI/YAML 默认冲突、启动重复扫描、原生域数据 batch 契约、几何/监督/时序错误、pretrained/optimizer 实际加载与更新、OPE 协议检查。
P1 同步可完成：训练统计/日志、checkpoint/watcher/复评、版本/依赖/README、结果分析接口。已等价留原实现。
P2 按需：多方法/属性/视频展示、真实 profile、多数据集扩展、多卡；缺少真实外部预测或数据可提供已验证入口并标 BLOCKED，不因此阻塞正式 HOT2023 训练。

一次开发周期的最小验证清单（不再逐轮或逐次启动重复执行）：

| 序号 | 检查 | 执行时机 |
|---|---|---|
| G0 | 参考源码、实际入口、resolved config、设备/依赖、split manifest、旧审计身份 | 一次轻量准备 |
| G1 | 受影响 reader/processing/sampler/box/metrics/loss、因果 state 等现有/新增快速单测；坐标内存 golden tests | 改动后运行一次 |
| G2 | CLI --help、配置覆盖、dataset/loader 代表性真实样本、resume/atomic/watcher 轻量集成；无需全量 loader 预扫 | 改动后一次；充分验证即可 |
| G3 | 各域真实首次 batch forward/backward、loss/梯度/实际参数 update、native CUDA；训练覆盖 | 正常训练内执行并记录 |
| G4 | 完成 epoch 权重→独立 watcher→完整 validation OPE→真实指标和文件 | 正常训练/测试内执行 |
| G5 | 日志及复现说明、旧结果口径兼容、变更证据、仍缺项与边界 | 交付时 |

注意：G3/G4 是正式 run 的运行时检查，不要求在正式训练前完成一次重复全量训练/测试。GPU/数据可用、G0–G2 必要检查通过后直接启动真实正式训练及独立测试；运行时发现真正 P0 错误，记录并暂停**该新 run**修复；不得停其他已有任务。若只修改日志、评估器、README、数值等价工程，优先现有权重/预测重新分析，无需重训30轮。若改变训练输入/监督/优化行为，启动独立完整 run。无法访问 GPU、数据或权重明确说明，不捏造通过和启动。不要反复运行耗时审计来“提高验证率”。对曾经59/69项通过等历史记录只能标历史，不计入当前实测。

正常启动后一边训练一边检查，不需要等待所有 P2 功能。不得将低 AUC 或 IoU 当作工程验收失败的唯一理由，不能依据 validation 结果自动更改方法或重新选超参。

## 11. 真实交付与报告（简洁、实测、可复现）

在工程本地按现有目录习惯记录一份 v0.5.3 R3 修改说明及必要实测文件，避免堆砌重复报告：

1. 实际 code commit/工作树、修改文件、真实参考 repo+commit+路径/行为、是否等价/修改/保留/阻塞。
2. 当前完整数据/训练/测试调用链及真实输入 shape、正式 resolved config、关键优化参数。
3. 修复的问题、最小证据、旧/新行为；初期 IoU 诊断区分已证实与待验证假设，不夸大。
4. 确认普通训练启动没有重复全量扫描；提供真实启动耗时或日志（可得时）、哪些检查移到批内/按需工具、未完成审计范围。sampler 覆盖真实按 epoch 报告。
5. G0–G5 实际 PASS/FAIL/BLOCKED/运行中、命令、退出码、测试样本/数量、结果路径。仅完成 CPU 检查不能标 GPU/完整 OPE PASS。
6. 可复用命令、依赖清单、README、YAML、模型结构边界 diff、历史结果兼容、当前运行进程 PID/GPU/run_id/日志/权重/结果状态；没有运行则写原因。不要擅自假造服务器路径。
7. 若完成正式训练，报告所有完整轮次及分域结果、初期真实 LR/Base/Final IoU 变化、端到端测试证据；若任务仍在运行，报告实际进度和下一步读取日志命令。不能保证性能提高，也不能报告尚未完成轮次的完整指标。
8. 如果需未来改 Backbone、引入新 Adapter、重新设计 Mamba/Diffusion/定位模块，单独列出真实证据及待研究事项，本轮不做。

最终评价标准：当前 HOT 项目应当像成熟跟踪工程一样简洁——可按真实命令迅速开始训练，按批加载，完整覆盖训练样本，按轮保存与独立测试，预测和指标可复算；非方法部分有真实领域源码依据；模型方法保持独立。用实际实验数据，而非新增审计成本或结构复杂度，判断下一阶段科研方向。
