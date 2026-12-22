# Diffusion–Mamba–HST KPF4｜Codex 统一执行规范 v0.5.2：原生波段同域批次、DaSSP-Net 双表示空谱交互、五项正确性验收、KPF4 标准训练测试

## 0. 目标及不可违反的要求

在服务器实际最新版基础上实施唯一正式主模型 KPF4（继承上一版 v0.4.8 模型设计，本文件为 v0.5.2 执行规范，不另造模型）；优先落实 §13（本轮最高优先级修订）、§12 训练/测试数据加载及 G5、§11 G1–G4 正确性门禁、§4 数据采样/裁剪/因果协议，并完善训练、测试、日志和结果输出；不要只写方案、空接口、虚构日志。以实际 git status/commit/diff、代码、配置、checkpoint、完整近期日志核验当前版本。聊天中用户提供的阶段结果：epoch10 AUC27.37%/DP20 42.96%，epoch11 28.22%/41.96%，epoch12 19.38%/28.69%，所示已保存14轮、正在第15轮；不是最新服务器结果或最终指标，不能直接判断过拟合。现有正式运行、旧模型、权重、日志和结果保留；不抢占其他任务资源。此轮只实现并正式训练 KPF4，暂不安排消融或多模型实验。单测、梯度、数据、缓存、指标对拍及实际 GPU preflight 是正确性验收。

固定 SSTtrack_newenv；HOT2023 training 全部合规样本参与训练，validation 全部序列用于独立 OPE 测试。不从 training 另划 val/dev，不另建 test，不用 validation 拟合统计、调 LR、模型结构、阈值或提前停止。逐 epoch checkpoint 和独立异步评估，完整报告各轮，若报告按 validation 选出的 best，明确非独立盲测结果。正式默认30轮、seed0、NFE4，用户明确指定优先。验收成功且资源可用之后直接执行正式训练；无 GPU、真实数据、可信权重、环境冲突等则据实报具体阻塞。不得以 toy/synthetic/CPU reference 替代实际结果。禁止向外部上传私有源码、科研数据、权重、日志；默认本地 TensorBoard，不启用外部 WandB。

## 1. 源码证据（修改先核查真实文件）

各引用为固定 commit 源码，需在服务器复核真实类、行号、函数、参数和实际调用，阅读许可证。保存 docs/SOURCE_AUDIT_KPF4.tsv（repo, commit, blob SHA, path, line/function, observed fact, independent design, diff, test, outcome），区分 verified_source、paper_only、unavailable、independent_design；不能因有 README 或伪代码就声称复现。保留旧证据。下面 CSSTrack-HOT2020 源码不冒称 HOT2023 专用实现；未获得可读源码项目只作论文参考。外部结构借鉴独立实现，不照搬无关机制。

### 1.1 模型参考

- [CSSTrack HiViT](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/models/csstrack/hivit.py#L94-L269)、[base_backbone](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/models/csstrack/base_backbone.py#L36-L106)、[csstrack](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/models/csstrack/csstrack.py#L66-L249)：inner subpatch/merge、z/x joint、配对分组；保留全带和四软组，不硬选3×3波段。轻量 native stem 非实际 HiViT-Base。
- [CSSTrack train_script](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/train/train_script.py#L125-L177)：实际加载 AQATrack checkpoint 及 freeze，不等于该权重无污染。
- [DaSSP-Net ostrack_prompt](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/models/vipt/ostrack_prompt.py#L95-L183)、[vit_ce_prompt_all](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/models/vipt/vit_ce_prompt_all.py#L289-L397)：真实预训练 ViT 加载、深层 HSI prompt 与联合编码；保留规则 dense grid，禁 CE。
- [CSSTrack head](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/models/layers/head.py)、[DaSSP-Net head](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/models/layers/head.py)：CenterPredictor 实际 center/offset/size 分支，独立实现兼容本项目坐标/响应尺度。
- [HyperTrack_online](https://github.com/supertyd/HyperTrack/blob/dfec0fbb02a0435a3620daf390a27c8a3739cbfc/lib/models/HyperTrack/HyperTrack_online.py#L53-L147)、[HoTMoE vit_prompt](https://github.com/supertyd/hotmoe/blob/ed43b0dd03fd1643d5fd136d6c1f95aeb5b27d04/lib/models/hotmoe/vit_prompt.py#L441-L497)、[ODTrack](https://github.com/GXNU-ZhongLab/ODTrack/blob/88c0a8e4b50faa8fe4e087f1f4b634dc78b6911d/lib/models/odtrack/odtrack.py#L41-L60)：空间交互、光谱融合、隐式时序。只缓存无 current search 依赖的模板特征，不复制硬专家、stop-grad。
- [DiffusionTrack](https://github.com/VISION-SJTU/DiffusionTrack/blob/1910ff52ef1fd879961258a378563eba270bf983/lib/models/diffusiontrack/diffusiontrack.py#L364-L422)：公开 box 版本条件 x0/DDIM，不称论文 point-set 完整复现，不复制阈值候选更新。
- [Mamba](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/modules/mamba_simple.py#L208-L253)、[ZigMa](https://github.com/CompVis/zigma/blob/37d837bfb787cbd2c349d8bc37596c2009443187/model_zigma.py)、[DiM](https://github.com/tyshiwo1/DiM-DiffusionMamba/blob/292b2285de2f979cf5ac84ab90cbee20cdf1f2f3/mamba_attn_diff/models/normalization.py)、[Diff-Mamba](https://github.com/maluan-ml/Diff-Mamba/blob/f0da2e3dbb4bf4c4e2a924ac3514af18bb157259/models/archs/model.py#L75-L93)：selective SSM/scan order、条件调制、局部FFN，非图像生成任务。
- 已核查聊天本地旧 v0.4.1 的 configs/experiments.yaml B4/B4d、lib/models/dmhst/tracker.py、actors/dmhst.py：已有 object=residual 的 (response-base.detach())/2、full_state(base+2*p)、base loss；在服务器最新版重新查看，不冒称旧 B4 已跑好。response_style=local 旧校验只允许 response，新 residual 需实际改 validator 与 loss/readout，避免重复 full_state。

### 1.2 训练与测试参考（本轮重点）

| 真实文件 | 观察机制及本项目采用边界 |
|---|---|
| [CSSTrack LTRTrainer](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/train/trainers/ltr_trainer.py#L144-L224) | _update_stats / _print_stats / _stats_new_epoch / _write_tensorboard；AverageMeter batch 加权；[train: epoch,i/total] FPS DataTime ForwardTime TotalTime、settings.log_file、LR/TB；默认 print_interval10。我们区分 clip/s 与 search frame/s。 |
| [DaSSP-Net LTRTrainer](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/train/trainers/ltr_trainer.py#L139-L216)、[HyperTrack LTRTrainer](https://github.com/supertyd/HyperTrack/blob/dfec0fbb02a0435a3620daf390a27c8a3739cbfc/lib/train/trainers/ltr_trainer.py)、[HoTMoE LTRTrainer](https://github.com/supertyd/hotmoe/blob/ed43b0dd03fd1643d5fd136d6c1f95aeb5b27d04/lib/train/trainers/ltr_trainer.py) | Actor status、批次均值、学习率、TensorBoard；DaSSP所读版本打印间隔实际写死10，本工程配置化。 |
| [CSSTrack stats.py](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/train/admin/stats.py)、[tensorboard.py](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/train/admin/tensorboard.py) | AverageMeter.update(n) 和 epoch history；SummaryWriter.add_scalar；不外发。 |
| [CSSTrack actor](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/train/actors/csstrack.py#L57-L106) | Loss/total, giou, l1, location, cg, IoU；KPF4按 base/final/diffusion 分项。拒绝其异常后 0 loss 的容错写法。 |
| [DaSSP-Net base_functions](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/train/base_functions.py#L185-L248) | 分组 LR 与 backbone multiplier 或 prompt-only freeze；新参数组先 freeze 再建 optimizer。 |
| [CSSTrack BaseTrainer](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/train/trainers/base_trainer.py#L62-L147)、[DaSSP-Net BaseTrainer](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/train/trainers/base_trainer.py)、[HyperTrack BaseTrainer](https://github.com/supertyd/HyperTrack/blob/dfec0fbb02a0435a3620daf390a27c8a3739cbfc/lib/train/trainers/base_trainer.py)、[HoTMoE BaseTrainer](https://github.com/supertyd/hotmoe/blob/ed43b0dd03fd1643d5fd136d6c1f95aeb5b27d04/lib/train/trainers/base_trainer.py) | checkpoint 临时文件 rename；实际 CSS每10轮/DaSSP每5轮/HyperTrack每轮/HoTMoE配置间隔默认1。KPF4每轮强制保存。 |
| [CSSTrack test_epoch](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/tracking/test_epoch.py)、[parameter](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/test/parameter/csstrack.py)、[tracker](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/test/tracker/csstrack.py) | 指定 checkpoint、initialize/track；test_epoch 并非自动 watcher，保留本工程独立队列。 |
| [CSSTrack running](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/test/evaluation/running.py#L11-L116)、[DaSSP-Net running](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/test/evaluation/running.py#L27-L101)、[HyperTrack running](https://github.com/supertyd/HyperTrack/blob/dfec0fbb02a0435a3620daf390a27c8a3739cbfc/lib/test/evaluation/running.py)、[HoTMoE running](https://github.com/supertyd/hotmoe/blob/ed43b0dd03fd1643d5fd136d6c1f95aeb5b27d04/lib/test/evaluation/running.py) | 原始文件名 seq.txt comma-separated int bbox；CSSTrack 此版仅定义 save_time 未调用，后三者确有 time→seq_time.txt；保留浮点权威结果，额外标准导出。 |
| [CSSTrack extract_results](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/test/analysis/extract_results.py#L16-L162)、[plot_results](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/test/analysis/plot_results.py#L199-L214)、[analysis_results](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/tracking/analysis_results.py) | 21 IoU阈值 strict >、0…50 px <=、序列均值、AUC、DP20；该版强置首帧GT、默认 exclude_invalid_frames=False，有 int export 及缺失长度修补，与旧 KPF3 float/exclude-init/valid-only 不等同；不能偷偷换口径，不复制补齐。 |

### 1.3 数据流程参考

[CSSTrack processing](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/train/data/processing.py)、[sampler](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/train/data/sampler.py)、[base_functions](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/train/base_functions.py)、[DaSSP-Net hsi3d](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/train/dataset/hsi3d.py)、[DaSSP-Net processing](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/train/data/processing.py)、[HoTMoE hsi3d](https://github.com/supertyd/hotmoe/blob/ed43b0dd03fd1643d5fd136d6c1f95aeb5b27d04/lib/train/dataset/hsi3d.py)、[HyperTrack sampler](https://github.com/supertyd/HyperTrack/blob/dfec0fbb02a0435a3620daf390a27c8a3739cbfc/lib/train/data/sampler.py)：参考真实三域读取、因果采样、GT-jitter与 loader/processor 分离，拒绝固定样本总量、有放回、额外 val loader、硬编码私有数据路径与直接拼伪彩（本次分别输入 HSI 和配对 FC）。

当前聊天 v0.4.1 旧源码已见 trainer.run epoch JSONL/分项诊断/按样本梯度累积/原子权重；evaluation.runner 输出序号 CSV、metrics.json/sequence_metrics.csv/curves.csv；OnlineTracker 已 pred-centered crop、reset、generator；watch_epochs.py 有锁、partial、.complete、epochs.csv。服务器 v0.4.7 可能已增强，实际检查后在正确代码上增补，不重写可用逻辑。

## 2. 唯一 KPF4 主模型（前轮方案完整落实）

DSSAB（深层空谱适配 Backbone）、SCTM（光谱条件化时序 Mamba）、CRDMD（条件残差扩散 Mamba Decoder）。声明本项目设计而非外部论文原模块。

1. Native HSI：15/16/25 native bands 按真实传感器清单保持原生 C，禁止跨域光谱 padding；同域 microbatch；z128,x256,patch16；Nz64/Nx256；D128/G4。保留 KPF3 native hierarchical stem（内4×4子 Patch，32→64→128，规则外网格）、全带 residual 与四软组；真实 band mask 保证无效带含 sentinel NaN 不影响结果。不新增另一套完整大 Transformer。
2. 真实预训练 ViT-B/16，768/12 blocks/12 heads。核查用户服务器实际 ViPT_all.tar（曾提及但未确认存在、兼容或无污染）、来源/训练数据与 HOT2023 validation 独立、SHA、key/shape、覆盖率与数值加载对拍。若权重不可靠或不可匹配，用经证据确认的兼容通用 ViT-B/16 预训练 encoder 而非声称原 ViPT tracking checkpoint；仍不可用则报阻塞，禁止随机初始化称预训练。真实配对的官方 FalseColor（RGB 顺序）作为预训练 ViT 输入，独立原生 HSI 支路保留全带，取消 KPF4 旧 C→3 代理；见 §13；按权重实际归一化/patch/CLS/pos 约定适配、z/x 联合编码、禁 CE。未知物理波长标 unknown，若实际 band order 核验，用其 ordinal/meta，不伪造 nm。
3. 每3个 ViT block 一阶段，4阶段。阶段前以当前 z/x 各自的伪彩空间特征 Q/K、对齐原生 HSI 特征 V 做空谱适配，再 128→768 投影残差注入 ViT（§13）；阶段后 ViT 768→128 投影回 native feature，与本组/full-band交互，最终融合到 D128。每阶段实际消费与梯度 hook 验证；native支路轻量，不保留重复4层大型 joint backbone。旧 SpatialPrior 映射参考但其 z/x separate 和全体 no_grad 不能当新方案。
4. SCTM：通过初始模板 band 描述符+meta 产生固定 G4 soft assignment，同一 clip/序列组槽定义不随 search 重排；当前帧按可用 band mask 重新归一化，组内特征/组融合动态。若 search有而 template缺某band，用 missing descriptor +真实band meta，不捏造值，防空组。保留 StreamingVisualSSM 外部 Cache(conv,ssm,tokens)，G4/state8/conv3/expand1，FP32 recurrence、clip内 BPTT、每真实帧一次更新、序列 reset。它是功能式可微 SSM，不称官方 fused spatial Mamba。无 Anchor/Reference Box、可靠性阈值、短长时 memory、GT框条件/未来图像；DDIM 绝不重复状态推进。
5. CenterPredictor-style 三分支预测 R_base∈[-1,1]^(B×Nx×5)，center/offset/size 同现有局部响应场约定，真实 x/y stride、grid cell center、width/height与原图回映射。不能混用外部 xywh/cxcywh、cell0或0.5约定；不做两次 sigmoid，边界/不可表示 GT 不造假峰，明确 local support/可见性/预测几何。
6. 扩散对象 residual：r0=(R_gt-stopgrad(R_base))/2，同域规范；cosine VP T1000，x0 prediction，原75% uniform/25%实际4步时间网格训练，r_k=sqrt(a)r0+sqrt(1-a)eps；预测干净残差，R_final=R_base+2*r_hat 后合法域约束。base/final 各直接定位监督 focal+5 L1+2 GIoU；diffusion MSE分 heat fg/bg、local support geometry、0.1背景 geometry；原组aux权重从真实 cfg取得。总 loss 为 base+final+diff+aux 初始权重依据当前真实方案明确；检查 full_state 只组合一次、residual roundtrip、saturation、gradient。stopgrad 只用于残差监督构建，不切断最终定位和条件的可微路径。
7. 四层 Conditional Residual Diffusion Mamba Decoder D128/heads4：F密集256和R_base、timestep共同 adaptive norm；模板 Z64、4组池化16、temporal4=84 memory token，cross-attention query为噪声状态，KV固定同帧；native双向空间 Mamba row/column snake交替、state16/conv4/expand2；LocalGatedFFN；位置编码与逆序恢复。固定 F/M/R_base/真正 layer-KV cache 每帧一次，训练图不断开，时变 Q/timestep/SSM重算，不跨帧缓存 contextual Z。DDIM4, eta0，每帧使用最终细化响应而非手工切换。仅训练一个随机噪声步/帧，不声称训练每帧4步。空间 scan state 与 video cache分离。
8. 冻结 ViT patch和前8 blocks，后4低LR1e-5；原生/投影/adapter/temporal/head/decoder新参数1e-4正常训。冻结层仍需对输入prompt求导，禁全体 no_grad。参数组在 freeze 后构建，记录实际更新、梯度和未加载键。不用 KPF3 optimizer 直接 resume KPF4。各超参数为起始设计非已优化，资源预检不能偷缩模型。

## 3. 代码结构（相近 HST 工程职责，旧入口兼容）

目标新增/调整：
- experiments/dmhst/hot2023/kpf4.yaml，与旧 kpf3.yaml保留；experiments/debug/kpf4_smoke.yaml；lib/config 严格 schema、唯一 resolved YAML、实际新增 KPF4 注册；CLI override 明确，禁止前缀路由落到旧 variant、未知设置无声忽略、评估修改训练 yaml。
- lib/models/dmhst/backbones/{hierarchical,pretrained_vit,spectral_grouping,spectral_spatial_adapter}.py；layers/{mixer,temporal}.py；heads/{center_head,box_codec}.py；decoders/{multi_condition,residual_diffusion,diffusion}.py；tracker.py。
- lib/train/admin/{environment,settings,stats,tensorboard,logging}.py；dataset/、data/{processing,processing_utils,sampler,transforms,loader}.py；actors/{base_actor,dmhst}.py；trainers/{base_trainer,ltr_trainer}.py；base_functions.py、train_script.py。实际现有 trainer.py 等保留兼容或合理职责重构，不创建空壳。train_script 组装 settings/loader/model/actor/optimizer/scheduler/trainer，Trainer管理循环/checkpoint，Actor管理监督。
- lib/test/parameter/dmhst.py（解析权重+saved cfg）、tracker/dmhst.py（initialize/track）、evaluation/{data,tracker,running,metrics,runner}.py、analysis/{extract_results,plot_results,profile}.py。tracking/{train,test,test_epoch,analysis_results,profile}.py；scripts/{preflight,train_and_watch,watch_epochs}.py 升级、保留实际旧 CLI；tests/docs。

## 4. 数据管线、采样、裁剪与因果流程（v0.4.9 任务规范重点）

**不改变 §2 的 KPF4 主模型，不引入其他项目的时序框条件、人工阈值或新的消融。** 以真实服务器最新版为准，先从数据入口追踪到 loss、initialize/track、evaluation 的实际调用。以下为具体执行规范，不只是增加文件名。若真实数据与先验不同，记录证据并报告；不编造数据结构或统计结果。旧版本配置、实验可复现。

### 4.1 真实源码证据与继承边界

沿用 §1 固定 commit，再逐项核查下面函数、调用者及配置；表中行号为所读取版本。保存文件级 blob SHA、行号及本项目对应实现、验收结果到 docs/SOURCE_AUDIT_KPF4.tsv 和 docs/DATA_PIPELINE_KPF4.md。

| 参考代码（可直接定位） | 已观察机制 | KPF4 的落地及差异 |
|---|---|---|
| [CSSTrack STARKProcessing](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/train/data/processing.py#L69-L124)，blob 3accc9e03cd7127f630b70caebe88d5c9687986f | 基于当前帧标注的中心与尺度扰动、模板/搜索共享 joint transform、crop 后 bbox/attention mask 一致处理 | 采用中心扰动公式；单一规范坐标；原生高光谱多通道；不复制样本失败后随机替换。 |
| [CSSTrack processing_utils](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/train/data/processing_utils.py#L12-L108)，blob 394a10b08b4b6f8f14d562185f467b69c86d0d96 | 面积平方根乘 factor、ceil、round crop 原点、常数填充、resize、归一化 xywh；其像素中心、padding 边界约定具体见源码 | 学习方形 context crop；保留本工程连续坐标 grid_sample，不直接混用其整数裁剪与 (size-1)/2 公式。 |
| [CSSTrack TrackingSampler](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/train/data/sampler.py#L75-L142)，blob e20e9618041babab32d7f1cd5a0bc35da8c35e6e | visible 范围内搜索晚于模板；实际 random.choices 有放回，扩大 gap 找帧 | 同序列且严格有序、无放回、bounded span、全 eligible anchor 覆盖，短 clip 不丢弃。 |
| [CSSTrack config](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/config/csstrack/config.py#L84-L115)，blob 8a71b490f6bdae863a5d7adcbc933a82d261ad84 | 默认 search SIZE320/FACTOR5/center4.5/scale0.5、template128/2/0/0、SEARCH.NUMBER=1；不等于特定实验覆盖值 | KPF4 保留256网格、较温和的显式 jitter、搜索帧数3；是独立初始参数，不声称 CSSTrack 参数复现。 |
| [DaSSP-Net ViPTProcessing](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/train/data/processing.py#L71-L130)、[HoTMoE HotMoEProcessing](https://github.com/supertyd/hotmoe/blob/ed43b0dd03fd1643d5fd136d6c1f95aeb5b27d04/lib/train/data/processing.py#L71-L130) | 同样的 exp scale / uniform center jitter、joint transform、jittered_center_crop | 统一训练和推理 crop 工具，统一所有真实波段及 bbox；保留自己的预测响应坐标。 |
| [DaSSP-Net HSI3D](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/train/dataset/hsi3d.py#L107-L180)，blob 417f69bfe69f0c3baa969b78bc91a335f9f220de | X2Cube 按 mosaic tile 拆带；4×4 VIS/RedNIR、5×5 NIR；RedNIR 取前15，逐带 minmax 到 uint8 | 核对当前实际 sensor layout、真实 band 顺序、原始位深和 GT 坐标；不复制 uint8 量化或通道拼接；实际使用配对伪彩独立 ViT 输入。 |
| [HoTMoE HSI3D](https://github.com/supertyd/hotmoe/blob/ed43b0dd03fd1643d5fd136d6c1f95aeb5b27d04/lib/train/dataset/hsi3d.py#L104-L166)，blob 1e39bc147578cf4c87f0b2a68f98bc70923248f2 | 保留深度读取后做 minmax 到 uint8，mosaic 4×4/5×5，RedNIR 截最后一带，与 RGB/伪彩拼接；其 mosaic 归一化次序和 DaSSP 不同 | 只借鉴真实数据组织、模态识别；保持 native float32、mask 及光谱数值关系，不把两种处理混为一谈。 |
| [HyperTrack STARKProcessing / hypertrackProcessing](https://github.com/supertyd/HyperTrack/blob/dfec0fbb02a0435a3620daf390a27c8a3739cbfc/lib/train/data/processing.py#L158-L259)，blob 65a356135818a2e31caacbb1c78603253fb6d53d；[HyperTrack sampler](https://github.com/supertyd/HyperTrack/blob/dfec0fbb02a0435a3620daf390a27c8a3739cbfc/lib/train/data/sampler.py) | 中心/尺度扰动、共享变换；hypertrackProcessing 另有负 proposal 生成函数 | 采用 data/processing 分离与 causal 样本结构，不复制负 proposal 或 IoU 阈值。 |
| §1.1 HyperTrack/ODTrack 及现有 KPF3/KPF4 temporal 模块 | 隐式视觉时序传播作为研究参考 | 自己的因果 SCTM state、实际每帧更新、训练 clip BPTT；不声称这些项目使用本工程 Mamba 或相同状态协议。 |

当前聊天旧 v0.4.1 具体发现（不等于服务器 v0.4.7/最新状态）：lib/train/data/dataset.py 的 PairDataset 用上一有效 GT 的 top-left 加噪声再改变尺寸（可能额外移中心），ClipDataset 会排除不足3帧的起始 anchor、固定概率选择 index0、构造 GT history、target.clip(0,1)；augmentation.py 使用全局 np.random；sampler.py 只有 domain_weights 辅助；actors/dmhst.py 固定 B,T 全部时间步求平均；lib/data/processing.py 已有共享连续 square crop、to_crop/from_crop；OnlineTracker 已有上一预测裁剪与 reset。先核查最新版是否已经解决，再修复仍存在的问题；旧变体兼容，不做无效迁移。

### 4.2 数据集及数据流目录职责

- lib/train/dataset/{base_video_dataset,hot2023}.py：按 manifest 返回真实帧、annotation、valid/visible/absence（只有真实独立字段才使用）、band metadata；提供 get_sequence_info/get_frames。训练、测试共用 lib/data/hsi_reader.py 和 protocol；禁止两份互相漂移的解码。
- lib/train/data/sampler.py：eligible anchor inventory、按 epoch 生成 permutation 和同一序列的 template/search indices，记录 sample_id。dataset adapter 不偷偷换序列；sampling 与 decode、crop 解耦。
- lib/train/data/processing.py：接收采样帧及 bbox；jitter/crop/同步 target、padding mask、标签有效性；processing_utils.py 作为现有 lib/data/processing.py 的包装或唯一实现迁移并兼容旧 API，绝不训练/测试各写一套。
- lib/train/data/transforms.py：HSI-aware clip shared transforms，替换不确定全局 RNG；loader.py：显式 collate、pin_memory/workers、shuffle 权责及短 clip mask；base_functions.py 只组装 train loader。训练数据输出 TensorDict 或项目现有 typed dict。
- lib/train/actors/dmhst.py：白名单模型输入、逐 search 时间步与有效样本、target encoding、loss、BPTT；lib/models/dmhst：无真实路径、数据读取、GT crop 或评估逻辑；lib/test/tracker/dmhst.py：同解码/裁剪、仅首帧 GT、previous prediction 与 state；evaluator 独立读取全部 GT 用于计分。
- 完整训练流：training manifest → anchor sampler → HSI decoder → one template + 1..3 chronological searches → HSI transforms + crop/label codec → collate → causal actor → DSSAB/SCTM → R_base → conditional residual diffusion → loss/backward → checkpoint。测试：init/first box → 固定模板 → 当前帧/上一预测裁剪 → 同 backbone/SSM/base → 4-step DDIM → 解码/原图回映射 → commit state & box → next frame。严禁测试搜索 GT、训练时未来 search 进入过去 feature。

### 4.3 HOT2023 数据全覆盖与原生波段读取

1. 实际磁盘 training、validation 三域树从根枚举，确认标注文件格式、路径拼接、自然数值排序、frame ID 基数、重复文件名、序列实例身份、标注数与图像数、mosaic/cube/gt 坐标原始基准；所有训练序列全部纳入，无 training 新分割、data_fraction、人工难例筛除或 replacement。validation 用于完整 OPE，不参与归一化/训练。dataset root/manifest hash/每域每 split 统计固定。聊天阶段87序列、28330计分帧只是旧截图参考，须现场验证。
2. 先读位深和 dtype（例如单通道 uint16 PNG），禁止默认 RGB convert；明确 CHW/HWC/mosaic，从真实相机元数据或官方实现核实 4×4/5×5 tile 与波段映射；RedNIR 15/16 区分按真实定义。真实波长可得才填 nm，否则 ordinal+known=False；数据值域、offset/scale 来源和单位记录，不能按域猜测文件名或波长。先解码到空间立方体，再裁剪；标注坐标若是 mosaic/伪彩/其他尺寸映射必须用确证 scale 和原点一次转换；不可按通道数自动猜坐标。
3. 输出 float32 [C,H,W]、band_mask[C]、band_meta[C,2]，另有 paired falsecolor[3,H,W]（以当前实现实际约定为准）。mask 无效槽位用 masked_fill 清零而非 NaN*0，真实 valid band 非有限立即报明确错误；标准化/增强/插值后保持真实无效带为零。用明确传感器固定尺度或 training-only 统计，优先保留已验证现有 native value_offset/value_scale；若采用统计归一化，训练全集拟合一次并冻结到 checkpoint，测试禁止重新用全序列或 test split 估计。
4. 按物理帧文件 hash 和 decoded cube hash 审计，有相同帧的多目标按 (domain, sequence, target instance, frame) 保留独立；记录 split 重叠并确认性质，不偷偷删除/复制/改标签，也不擅自认定无污染。真实缺失/坏文件/错误坐标/非法标签逐项列明，阻塞严重数据错误；有明确 absent/ignored 语义才执行该语义。
5. all frames 读入及 label audit；manifest coverage 索引含 eligible anchor、template_only、invalid_label/absent/unknown、decode_failure，均给明确原因。不能把所有帧均作为有监督正样本（首有效模板无法无泄漏地作自己的 search）。全量训练指每轮每个可监督搜索 anchor 都被实际处理，而不是随机抽大约相同数量。

### 4.4 严格因果的全量采样（reference causal mode，独立 coverage 改造）

定义源序列帧编号严格升序，valid bbox 为有限、正面积并满足数据集定义的有效标注（可见与标注有效不混为同义；有标注遮挡帧按实际语义保留）。eligible anchor 为具有合法过去模板且可提供监督的 search j；每序列最早合规模板帧 f0 不作为搜索 anchor；没有任何可用模板或监督的序列预检报告而非静默忽略。

- 每 epoch 显式构造全部 eligible (domain,seq,target,j) permutation，shuffle without replacement，drop_last=False；sampler 和 loader 不重复 shuffle，不用 WeightedRandomSampler(replacement=True)、随机重试换样本、固定 SAMPLE_PER_EPOCH 截断。单卡最终 anchor unique_seen == eligible、重复数0；DDP 若未来支持不得为整除悄悄补重复，另做正确性设计。
- j 是该 clip 最后 search；从 [max(f0+1,j-clip_span+1),j) 中挑选不超过2个合法上下文 search，加上 j 得到1..3帧，排序且无放回。保留 contiguous_prob=0.5（仅当完整连续合法3帧存在）；另一分支无放回采样，允许非连续，也不强制非连续。clip_span=12 为初始建议（若已存在经核查的 KPF4 实际参数，在首次训练前锁定并记录差异）；不用无限扩大时窗。模板从严格早于最早 search 的合法帧选，first_valid 概率0.7、其他过去有效模板均匀选；first_valid 不等于数组 index0。模板选择与搜索只依赖该 clip 可用标注，不窥未来作条件。
- 例：合法帧 [0,1,3,6,8]，j=1 → z=0、x=[1]；j=3 → z=0、x=[1,3]；j=8 可采 x=[3,6,8]、z=0 或1。每一 j 都要成为一次 anchor。上下文可跨不同 clip 重复，但不是 anchor 重复；分别记录 coverage 和 search observation multiplicity。
- 短序列/边界 clip 右 padding 到 T=3，temporal_valid[B,T] 标记真实帧。padding 不能复制有效帧并当它是真的，也不能推进 cache、产生梯度/Loss、计入 FPS 或有效样本数。Actor 按 active indices gather 对应 batch、state，逐真实观察 forward 后 out-of-place scatter 回 state；保留 autograd，不在原 Cache 破坏 in-place；保证 batch 不同有效长度混合。每条 clip 独立 reset。不支持变长前不能以丢 anchor 代替。
- 如果数据集明确给出了 absent 且可靠可监督负帧，则按原标注保留，训练以 last past valid GT 为其 crop reference，仅监督热图背景及合法 neutral residual；无明确 absence 时不得把缺失或无效 bbox 自造为负样本，不从其他 track 推测；全部未满足监督条件者进入 audit。无未来帧 crop 或标注参与前一时刻输入。
- 采样和各类增广 RNG 以 stable hash(seed, epoch, dataset index, purpose) 生成，独立于 worker 调度/Python hash；persistent_workers 实际传播 epoch；记录 RNG/permutation/resume cursor，保证相同数据、seed、epoch 跨 worker 数复现索引与增广，同一 epoch 重启可重建。禁利用 validation 调采样分布。

### 4.5 与 HST 对齐的 crop/jitter 与可逆坐标协议

训练 **当前 search GT 中心加扰动**，不是固定上一 GT 中心；GT 只用于离线 sample processing / target construction，不作为网络位置条件。模板固定、模板 crop 不抖动。测试 **上一帧预测框中心和尺寸** 得到当前连续搜索区域，第一帧 annotation 唯一可进入 tracker 的 GT。保持训练宽扰动覆盖局部运动，不使用预测可靠性门、重定位阈值、自适应搜索倍数或额外 reference box embedding。

- xywh 原图 cube 连续边界坐标（左上边界原点，像素中心 i+0.5），原始 bbox [x,y,w,h]，c=(x+w/2,y+h/2)。按照 CSSTrack、DaSSP、HyperTrack、HoTMoE _get_jittered_box：
  jittered_wh = (w,h) * exp(scale_jitter * randn(2))；
  jittered_center = c + sqrt(jittered_w*jittered_h) * center_jitter * (rand(2)-0.5)；
  jittered_xy = jittered_center - jittered_wh/2。
  center/scale 不直接噪声 top-left，不对全带独立变化。
- 方形边长 L=max(2,ceil(sqrt(w' h')*factor))，浮点 origin (l,t)=c'-L/2；共享 CropSpec(l,t,L,out_size, coordinate_version)；测试 w',h',c' = previous prediction，无 jitter。训练和测试同一个函数。
- 参考项目使用整数 origin、cv.resize 和 normalized xywh；本工程选择连续浮点 origin、grid_sample bilinear、zero padding、align_corners=False，刻意保持现有连续坐标范式（唯一明确改变为 ceil side，请对旧配置分版本，禁止用新 codec 推理旧 checkpoint）。采样点 px=l+(i+0.5)*L/out_size，py 类似；归一化 grid = 2*px/W-1,2*py/H-1。不得混入 (size-1)/2、错误 half-cell 或两次加偏移。numpy/torch/CPU/CUDA 对拍。
- GT crop target cxcywh = [(cx-l)/L,(cy-t)/L,w/L,h/L]；from_crop 唯一逆变换，原图 xywh 左上由 center-width/2 得到。未裁剪的 raw target 保留原几何，不提前 clamp(0,1)。空间 padding/valid mask 同一 CropSpec、同一翻转，记录真实支持（像素采样中心 in-bounds / 可选 fractional bilinear support），与 spectral band mask、temporal_valid 区分。保持 dense grid；不新增硬阈值跳过 padded token 或手工解码筛选，mask 首先用于几何/预处理诊断。不得在归一化后 padding 非零、或 resize mask/坐标版本不一致。
- 默认 template SIZE128 FACTOR2.0 CENTER_JITTER0 SCALE_JITTER0；search SIZE256 FACTOR4.0 CENTER_JITTER3.0 SCALE_JITTER0.25（本工程预声明起始值，较 CSSTrack 默认4.5/0.5温和，与旧 v0.4.1 的按 w/h 正态偏移不等价，论文未证实最优）。锁定 train/test config；在 training-only preflight 记录 center/scale jitter 与裁剪后 target 分布、crop padding、出界/geometry support。检查是否存在明显实现错误，不做多配置验证搜索，不基于 validation 改参数。
- 测试回映射输出有限正尺寸；检查原有公共 benchmark clip_box 是否真实启用，若已有保留并记录其坐标口径；无明文规则不额外加经验最小框、置信度回退或平滑。非法输出报错并保留部分结果，不假装成功。完整测试顺序逐帧调用 track，包括真实 absent/invalid GT 帧（这些只影响 evaluator 计分，不影响 tracker 推理）。

### 4.6 光谱/空间增强、模板一致性、监督掩码

- clip 采样一次共同的 horizontal flip（默认0.5，若真实 cfg 已定则按锁定值）；template 只 decode/crop/transform 一次，所有真实 search 同一 flip 决策，x center→1-x，宽高不变，所有对齐 mask 同步；不对每帧各自随机改变 band 槽/几何坐标系。原图坐标与翻转后的 crop target 通过明确 transform 链恢复，用于训练诊断。禁止 RGB grayscale、独立 RGB color jitter、波段重排；ViT C→3 空间投影归一化只在适配器使用。
- 光谱 gain（当前配置若有且已验证）同一真实 band/clip 一次、模板与 search 共享，spectral dropout 默认0 除非 KPF4 已明确、训练合法 band 保留；不强行将 search band mask 与 template mask 取交集而丢掉真实可用波段。启用的话在对应实际存在槽同步随机决策，保持每帧至少一个真实 band，对无法一致处理的情况记录并采用明确规则；mask 与数值同时更新；不污染真实 band meta。测试禁随机增强，template immutable。
- 分离 annotation_valid/known_absent、supervision_valid、center_in_crop、geom_representable、temporal_valid、band_mask、crop spatial mask。当前正样本原 center 在 [0,1) 内，产生正常 Gaussian heat + 唯一 GT cell peak；中心在外时 heat 全0，不造边界峰；明确 absence 同样 heat negative。center 在内但是 w 或 h>1（响应场尺寸域限制），仍有 heat 正样本，但几何定位监督禁用；原 raw target 保留，不能截宽高伪造真值。unknown/ignored annotation 无监督，绝不能给全0 heat 冒充负样本。pad 完全跳过。
- 与 §2 CRDMD 对接：local geometry support 仅 center delta 的真实 grid-cell 单位绝对值≤1、中心在内、geometry 合法及真实有效监督；支撑外 field neutral 0（-1..1编码）；heat 背景 -1。仅对明确可监督的时间步计算 base/final focal 与 diff heat/geometry/background；背景 geometry neutral 正则可以按 §2 权重应用；对正例不可表示几何的整帧 geometry diffusion/L1/GIoU 屏蔽，避免将其伪造成全背景几何。所有 loss mask 与残差组合/目标构造一致，fp32 numerator/denominator，统一 box codec；center 在内的 target index 使用实际 head grid，测试 argmax，不准 GT cell 选输出。
- 每 clip 每个真实合法 search 都参与监督，前文采样中的上下文重复不是额外 anchor；记录监督次数/每域及 loss 权重。per-frame 或 per-support 归约如 §5 中明确声明；建议每个有效监督帧内部先分别计算 heat/geometry 支持域均值，再对真实有效监督帧取均值；gather 之后才计算数据损失；整个 gradient accumulation 窗口以实际有监督帧计数加权，不能简单对每个 microbatch/时刻平均，DDIM 不参与训练多步展开。不同 loss 的支持域分母为0时统计 NA，按已声明规则贡献0，不吞异常。

### 4.7 因果边界与 Actor / OnlineTracker 可执行契约

collate 输出示例（实际 API 可兼容调整但职责不变）：template_hsi[B,C,128,128]、search_hsi[B,T,C,256,256]、template_fc[B,3,128,128]、search_fc[B,T,3,256,256]，template_band_mask、search_band_mask、template_band_meta、search_band_meta、temporal_valid[B,T]、training-only targets/masks、审计 metadata（序列/帧号/CropSpec）。Actor 明确拆开：
  model inputs = one paired HSI/FC template + 当前 paired HSI/FC search + 对应 spectral mask/meta + 上一真实时间步视觉 cache；（可选当前 crop spatial mask 仅若实际架构使用并说明）。
  labels/metadata = raw target, GT crop reference, frame indices, target validity, crop transform，仅处理/监督/诊断。
禁止整批无过滤传 model.context；KPF4 不产生、不消费 GT history、上一 GT box、reference box、GT heat/target embedding（扩散训练依法使用 noisy residual 作监督输入例外：只进 denoiser，不进 backbone/SCTM 或缓存）。时间步 embedding 是 diffusion k，不是绝对视频帧号。真实帧顺序只用于确定遍历次序，不强迫严格连续训练、不把时间间隔当运动先验。无需构造未来 search token 后统一双向时序 attention。

- train: zero state at clip start；DSSAB 当前图像与固定模板交互，SCTM 从 s_prev 更新 s_cur（state 只源于视觉），base/head及 denoiser 条件读取 s_cur，每真实观察调用一次 context/advance，BPTT 保留跨 search 的梯度；不将 diffusion 的 target/timestep/noise/predicted box 写入视觉状态。在线 state 与 decoder 空间 scan state 隔离。DDIM 四次共用同一 context 和真实 layer KV；更新次数不随 NFE。
- test: initialize(first_cube,first_box)；明示 cache 初始化约定（与 train 空 cache 一致，模板只作条件），缓存仅模板自身不依赖 search 的特征；online 的 track(frame) 最小接口不接受 sequence GT、未来 path list、target validity 或 evaluator 传来的隐藏字段。每次 current image 到达，使用 previous_pred→shared CropSpec→visual state→R_base→noise→DDIM4→decode→inverse map→记录 box/new_state。预测成功后一次提交状态和 box；失败报错。warmup 使用临时 state/RNG，不改变正式初态；新序列、不同 checkpoint 均 reset state/template/RNG；每序列 deterministic seed，不依赖评估 worker 顺序。
- 测试中的 prev prediction 是裁剪/坐标工具，不作为 Mamba 或 Decoder 的显式坐标 token；当前 GT-jitter 训练与预测中心测试的分布差是已知 protocol 差异，不声称两者相同；不要不经用户要求新增 scheduled sampling、伪历史框、第二套训练阶段。
- 允许 denoiser 内对当前帧空间双向 scan、当前 template–search joint encoder。因果限制针对真实视频时间维度，当前 crop 的空间双向处理不等于未来泄漏。训练早期时刻运行到当前位置与包含未来搜索帧的完整 clip 前缀，在固定输入/随机噪声/增广（eval mode 或锁定 stochastic RNG）下应一致。改变后续 GT/图像不能改变其早期已处理图像、model feature/cache/output（训练 target/residual loss 的依法依赖除外）。验证 test tracker 与 evaluator 隔离：替换第2帧以后全部 GT 或 validity，预测、CropSpec、cache checksum 完全不变。

### 4.8 实际数据预检、日志与测试（此为工程验收，不是消融实验）

新建 tests/test_hot2023_reader.py, test_anchor_sampler.py, test_crop_codec.py, test_clip_collate.py, test_causal_actor.py, test_online_no_gt.py（按现有命名兼容），实际运行旧测试和新增测试。以下每项必须有执行返回码和可复现证据：
- mosaic tile 位置编码已知的合成图对参考 X2Cube 展开对拍，不复用同一个实现做 expected；真实三域原始帧、dtype、bands、GT 对齐可视化；mask invalid sentinel、极小框、无效标注、边界、同名序列、frame 排序和真实 decoded hash。
- synthetic coverage：长度1/2/3/长序列、前部帧无效、非连续/缺标注、有真实 absence、短 clip 及 nonreplacement；complete epoch 扫描 anchor ID，检查每域、所有序列及唯一 anchor、无随机换样；复现 workers=0/4、重启/下轮；在真实 training 全量索引上独立扫描（不把索引扫描说成已训练）；实际 epoch 也记录已消费 anchor。
- crop 双向 roundtrip 精度：已知梯度图像、多波段棋盘 pattern、四边 padding、flip twice、large target、outside center、exact grid cell offset、fractional origin、train/test 相同 box/jitter=0 的同像素结果；几何误差定义及容差明确，常规尺寸建议 FP32 原图回映射≤1e-4~1e-3像素按数值尺度声明。参考整数 crop 与连续 crop 差异单独记录，不强求像素完全等同。
- B,T 混合长度短 clip vs 单样本相同输入梯度/输出（控制随机噪声、归约权重）；无 pad state/loss、cache reset、早时刻不依赖未来图像及标签、clip BPTT 梯度、前缀 invariance、once-per-frame/NFE4、test 全序列按上一 prediction 裁剪、替换 future GT 无变化、独立 eval 每序列 reset；受监督中心在外及不可表示 geometry 不造假峰。
- 生成 data_audit/manifest_summary.json、anchors_per_sequence.csv、epoch_coverage.csv、decode_errors.csv、label_audit.csv、crop_diagnostics.csv（各域 quantiles + mask/geometry 支持率）、sampling_examples.json、data_pipeline_examples/ 可视化（真实 training 三域模板/搜索原图及 crop、实际真值、jitter 框、维度与时序编号；仅内部审计文件）、source_audit、preflight.json。空错误表也有 schema；不能伪造全量已跑、只读若干序列却称完整。
- 每 epoch 记录 sample coverage actual unique_seen/expected、processed positives/absence/unknown/geometry invalid/outside crop、real search observations、pad count、clip len/gap histogram、各域实际 loss denominator、I/O 与 decode 时间。validation 结果另存全序列完整 OPE；数据统计或可视化不应改变模型训练/测试采样结果。

### 4.9 正式训练参数及优化器（延续 v0.4.8）

每 microbatch：data→H2D→actor逐真实 search/上下文/初步定位/随机噪声残差/去噪/定位与扩散loss→backward→accumulate→unscale/clip→optimizer/scaler/scheduler→detached status。梯度归一按 4.6 实际有效监督帧计数；默认物理batch4×accum4 effective16 clips（末尾不足16正常处理），真实 ViT 并发显存预检后确认，不暗缩模型。AdamW，new1e-4/ViT后4 1e-5，weight_decay1e-4，gradclip1.0；建议前三轮 warmup 后 cosine 到0.1倍初始 LR（预声明、按成功 optimizer steps 定义且保存 scheduler；非外部项目复现）。若实际用户配置不同则记录；不依据 validation 调整。AMP真实兼容，记录 skipped step，nonfinite fail closed 而非0 loss。

## 5. LTR 风格日志、机器可读统计、本地 TensorBoard

Actor返回 loss及 detached status，必须实际计算，不额外重跑网络：
- Loss/total；Loss/base、base_focal、base_l1、base_giou；Loss/final、final_focal、final_l1、final_giou；Loss/diffusion、diff_heat、diff_geometry、diff_background；Loss/spectral_aux。分项原始/加权和对账 total；numerator/denominator，空支持 NA/计数0，不能编造。
- IoU/train_base_argmax 和 IoU/train_final_x0_argmax（同次训练噪声下 argmax 解码与当前 GT 在同一 crop 比较）；如记GT cell IoU，单独命名，不冒充 argmax或4步OPE。按有效帧累计，逐域日志。训练阶段不要把 IoU 当 AUC/DP20。Diffusion/timestep_hist、residual_abs_mean、base/final saturation；group_mass/entropy、template assignment drift、state_norm、finite/call counts；以周期/epoch聚合不无界存所有特征。
- LearningRate/group_*、GradNorm/before_clip、Optimizer/success_steps、AMP/skipped_steps/scaler；Data/eligible,unique_seen,valid_frames,domain_counts；Time/data,h2d,forward,backward,optimizer,step,epoch,eta；Throughput/clips_per_s,search_frames_per_s；Memory/peak_allocated/reserved_mib。CUDA event/同步口径明确，CPU enqueue 不冒充GPU forward，统计采样避免每层全局 sync。训练吞吐量非评估 FPS。
- 每 PRINT_INTERVAL=10 batch、首批和末批记录 CSSTrack style [train: epoch, batch/num_batches]、FPS(clips/s)、search_frames/s、DataTime、H2D、Forward/BackwardTime、TotalTime、Loss/total/base/final/diffusion/中心/GIoU/L1、IoU两项、LR、GradNorm、Memory、ETA；当前窗口和 epoch 均值区分。rank0 单 writer，日志 + JSONL 同源，global_microstep 和 successful global_optimizer_step 区分。每轮 train_epochs.csv 含真实样本覆盖、各项loss、LR、更新步、耗时、权重路径/SHA；resume按 checkpoint reconcile不重复。异常附 epoch/batch/样本id/traceback，不能 silent catch。记录 training status 和实际 progress batch。
- 本地 torch.utils.tensorboard.SummaryWriter（检查依赖）train/step、train/epoch；eval/epoch 独立事件目录，watcher单写；CSV/JSON权威，TB仅显示；resume清理重复step或分segment并明确，禁止 WandB/隐私外传。
- 起始日志真实记录 git/config/manifest/weights SHA、env/sys.executable/Torch/CUDA/Mamba/GPU映射/版本、dataset domain counts、预训练加载/冻结/参数量/optimizer group、物理与有效batch、NFE及实际训练/测试协议。日志占位例子不得填假数值。

## 6. checkpoint/独立测试

每一 epoch 原子保存完整 model/optimizer/scaler/scheduler/epoch/globalstep/配置/seed/RNG或可验证epoch种子/manifest SHA/pretrain SHA/code/schema 到 canonical checkpoints/epoch_001.pt 等；不覆盖已发布，last.pt 只是便利指针不供 watcher。可提供外部项目 dmhst_ep0001.pth.tar 命名/格式显式兼容导出或只读别名，但禁止第二份权威 checkpoint 或把旧 model 键直接称 net 兼容。resume从连续最新不可变epoch，核验相同身份与训练状态，checkpoint与日志中断reconcile。新KPF4独立run_id，不改旧结果。

训练、watcher 独立进程，优先分卡；同卡仅经真实并行显存验证和显式 --allow-same-device。watcher 以 run_id + checkpoint/manifest hash + seed + NFE + protocol 唯一身份按 epoch 排队（防止不同目录重复执行同一正式评估）；历史额外评估不随意杀，复查命名明确且不重复纳入正式汇总。训练不等待评估，训练结束继续清空队列。状态 atomic JSON含实际 PID/epoch/batch/last_checkpoint、current_eval_epoch/seq/total、queue、completed/failed/interrupted、heartbeat/traceback；train.log/watch.log/supervisor.log separate。只有真实 child首batch/实际进程可见才称启动。失败保留 partial和错误，恢复补评，不写假完成。

tracking.test 读取完整 checkpoint config+model strict；Tracker.initialize(first image,first bbox/meta)，后逐帧 track(image/meta) 不接收后续GT或未来帧，状态reset、pred-centered crop、模板不手工更新、合法warmup不污染state/seed，固定所记录generator seed,NFE4,eta0。每帧 bbox原图xywh float，实际timing、decoder_calls；可选 raw response score非校准置信值。禁止失败时重置GT/上一框修补/静默跳过。如新增 tracking.test_epoch，实际解析 --checkpoint 或 --run/--epoch 及 --split --seed --device --nfe，调用统一 runner，保留旧CLI。
- 评估总序列/总帧以实际 validation manifest 和协议为准，历史截图87序列28330计分帧不是硬编码；每序列实际预测长度和标注有效性核对。日志 [Eval epoch {epoch} | i/N] domain/sequence,processed/scored frames,AUC,DP20,FPS(model/e2e),duration,ETA；局部统计不得冒充全域。
- 每 epoch 写临时 partial；预测 N×4、finite/size合法、domain/seq映射/所有帧覆盖、真实 timing/NFE、hash/config/seed/protocol、metrics和图表验证后 atomic publish .complete.json。已完成结果仅在真实身份/完整性校验后复用；未完成保留 partial/失败，安全补评，不能以 seq.txt存在判成功或伪造 metric。

## 7. 指标对齐（不能偷偷替换原比较口径）

历史本项目指标：float xywh、通常排除首帧、absent有效mask，IoU>0:0.05:1均值21点、中心误差<=20 px、跨序列平均主值、另 frame-weighted。先读取服务器 v0.4.7 saved protocol。保留其口径为主历史比较（唯一 protocol id），存比率0..1，百分比仅显示。CSSTrack source 强制pred首帧=GT、默认 exclude_invalid_frames=False、导出int及不同 inclusive endpoint约定。必须用相同真实/标准 synthetic predictions 对拍，不能因为 AUC/DP20 同名即宣称 HOT2023官方一致。单独以 hst_compat_csstrack_<commit> 标记源代码兼容口径，明确 include_init/valid denominator/quantization/threshold/aggregation；实际 HOT2023可信官方工具若获得并核验，另命名 official及版本，找不到明确 unavailable，绝不猜测。禁止复制其缺失长度pad/truncate/坏框回退。论文 SOTA比较使用确证相同协议，不能事后挑更高数值。
- 主指标 AUC、DP20、mean IoU、OP50/OP75（明确 strict >）；全域 sequence mean、各域及 frame-weighted、完整success/precision曲线、seq metrics/valid counts；归一化 precision 仅在真实公式和invalid语义对拍时输出。不虚构属性标签和曲线。domain宏均值≠全域序列均值。
- FPS=真实计时帧数/总时长；分model-only/end-to-end，初始化/IO/crop/回映射/warmup包含规则披露，ms CSV及秒time.txt，latency mean/p95、peakGPU allocated/reserved、实际 NFE；训练吞吐量与测试 FPS 分离，并发影响注明。隔离profile同一模型属测量非消融。统计参数total/trainable/FLOPs/MACs/scan未覆盖项，不能虚构速度或称全网线性。
- 所有分析从实际保存预测和GT/元数据重算，不重跑网络、不改预测。验证数据只用于 evaluation，不反馈训练。

## 8. 标准运行目录、结果文件、图表

新的唯一 run root 建议 output/dmhst/KPF4_HOT2023_seed0_<run_id>。以下是需实际实现的目标目录，不是当前已存在路径，兼容旧脚本：

    run.json / resolved_config.yaml / source_audit.tsv
    env/ data_audit/ preflight/
    logs/
      train.log  train_steps.jsonl  train_epochs.csv
      supervisor.log  watch.log  processes.json
      train_status.json  eval_status.json
    tensorboard/train/  tensorboard/eval/
    checkpoints/epoch_001.pt ... epoch_030.pt  last.pt
    evaluation/
      epochs.csv  epochs_by_domain.csv
      epoch_001/
        .complete.json  eval.log  protocol.json  metrics.json
        sequence_metrics.csv  domain_metrics.csv  curves.csv
        predictions/<safe_sequence_id>.csv
        frame_metrics/<safe_sequence_id>.csv
        tracking_results/<domain>/<sequence>.txt
        tracking_results/<domain>/<sequence>_time.txt
        result_plots/success_plot.pdf  precision_plot.pdf
        result_plots/success_plot.png  precision_plot.png
        result_plots/per_domain/
        report.md
      epoch_002/...
    result_plots/
      train_loss.pdf  train_iou.pdf  learning_rate.pdf
      auc_dp20_epochs.pdf  per_domain_epochs.pdf
      epoch_duration.pdf  training_test_summary.csv  final_report.md

- authoritative float N×4 predictions，原图 xywh、足够精度，文件名 safe ID+index mapping保留 original seq/domain/target ID，同名序列避免冲突；旧 loader若无header则兼容。standard seq.txt comma xywh，仅在外部工具要求时另导出整数，主指标保持float；quantization和对应协议清楚。time.txt 秒，每帧数量明确，初始化需真实测量，无假0；frame_metrics per frame id/valid/IoU/center error/calls/timing。不要全帧保存巨量 feature，诊断选预声明序列。
- epochs.csv 每 verified epoch/protocol 唯一、按序、atomic，列 run_id/epoch/status/variant/AUC/DP20/mean_iou/OP50/OP75/seq total-scored-skipped/frame counts/seed/NFE/FPS/latency/checkpoint SHA/manifest SHA/protocol/concurrency/eval duration。epochs_by_domain.csv 明确域及分母。失败/pending另状态，不写0充满指标。完整结果、预声明epoch30；如报告 best AUC/DP20 明确可能不同epoch及selection bias，不自动反向影响训练。
- 新 tracking.analysis_results 实际从保存结果生成图，核验 CLI --run/--epoch或--all-complete/--protocol；PDF vector + PNG(300dpi) + 源CSV/JSON。成功率阈值0..1，精度0..50px，训练 loss/IoU/LR/吞吐/时间及 epoch AUC/DP20、逐域曲线；不补点或用预测未来数据，未完成epoch保持缺失，禁止虚构SOTA对比。训练IoU注明 random-noise x0预测，不与 test AUC混标。

## 9. 环境、真实验收与启动（检查后直接训练）

固定 SSTtrack_newenv：核验 sys.executable/conda prefix、Python/Torch/CUDA/Mamba/causal_conv1d、numpy/yaml/PIL/scipy/tifffile、实际 ViT API、tensorboard/matplotlib、GPU映射、磁盘、资源。普通缺包在同环境核实兼容版本后补装；安装前后conda/pip/check实际记录，不sudo、不盲升共享runtime、不偷偷改CPU/reference。核心冲突需确认必要最小变更。native Mamba真实CUDA forward/backward，不只import。
- 旧全套 unit tests及新 tests：真实 pretrained loading/freeze/gradient flow, token及 mask, 三域同域 microbatch 交替训练、stage形状、四组固定槽、state reset/clip BPTT/one context per frame/NFE4、residual roundtrip/center head supervision/coordinate consistency/outside support、合法因果。以及 §4.8 数据流程测试和真实全量 manifest/anchor 审计。真实 GPU各域 batch +连续帧、optimizer updates、checkpoint恢复、实际memory/time。不存在的函数或测试不能写已通过。
- 新工程专项：log status numerator/denominator/不重复 sum、末批与grad accumulation、resumeLR/AMP/seed、JSON/CSV/TB事件可读及一致、实际CUDA timing、seq id冲突、float TXT导出/坐标/完整性、同预测metrics parity/init-policy、watcher queue/lock/partial/恢复/hash身份/跨目录重复认领、plot data读取。2epoch toy smoke+真实独立评估/分析仅用于工程测试，明确 synthetic。不得以合成数据结果替代真实HOT2023。
- 核实实际 manifest 路径，运行已有 scripts.build_manifest --layout ... --out ...，scripts.audit_manifest <manifest> --hash --decode --decoded-hash --max-bands 25（仅若实际 CLI 是 native 校验上界；若会填充通道，移除该旧机制并先改 CLI）；复核 --help 和真实输出；三域所有 frame 的原生 HSI/FC 配对 decode 和 coverage 明细。
- §11 G1–G4 与 §12 G5 正式 preflight 门禁全部通过才启动；每轮再核对实际训练 ledger 与状态/损失日志。最终实际配置：1 template + 1..3 ordered searches（最大3；短clip显式mask）、effective16、epoch30、seed0、NFE4、native，GPU/physical batch/AMP以预检为准；预训练权重必须真实加载并纳入 checkpoint。命令示例（先验证现有 CLI 与新 variant/实际权重路径，绝不照搬占位符）：

    conda activate SSTtrack_newenv
    MANIFEST=/actual/hot2023_manifest.json
    CFG=experiments/dmhst/hot2023/kpf4.yaml
    WEIGHTS=/actual/verified_vit_checkpoint
    RUN=output/dmhst/KPF4_HOT2023_seed0_v052
    TRAIN_GPU=cuda:0
    EVAL_GPU=cuda:1
    test -f "$CFG" && test -f "$MANIFEST" && test -f "$WEIGHTS" || exit 1
    test ! -e "$RUN" || exit 1
    mkdir -p "$RUN/logs"
    nohup "$(command -v python)" -u -m scripts.train_and_watch       --manifest "$MANIFEST" --config "$CFG" --variant KPF4 --out "$RUN"       --prior-weights "$WEIGHTS" --epochs 30 --batch-size 4 --workers 4       --seed 0 --nfe 4 --backend native --train-device "$TRAIN_GPU" --eval-device "$EVAL_GPU"       > "$RUN/logs/supervisor.log" 2>&1 &
    echo $! > "$RUN/logs/supervisor.pid"

若原KPF3仍运行、GPU不足，待实际资源满足再启动。训练+独立 watcher 子进程真实运行后给PID/路径/首step，不能只报告 supervisor。评估排队、训练结束后继续补齐。用户已授权正常训练，预检通过无需再询问。正式禁debug/synthetic/max_batches截断、禁止额外 val loader、禁止偷跑历史模型和消融。

## 10. 交付与纪律

实际 git diff、源码证据、架构/shape/API、训练与测试完整命令、resolved config、数据审计、预训练加载报告/ trainable-frozen 参数、单测/真实GPU/metric parity、复杂度、日志/PID、checkpoints、逐轮csv与PDF/PNG、最终说明。训练中报告真实 epoch/batch/已测与待测，全部训练和评估完成才说完成。若遇阻塞给真实证据和最小解决方案。KPF4模型选择、层数、LR、warmup属于预声明初始设计，尚无实验证明提升。聊天端仅核查旧本地版本与真实公开源码、用户提供的阶段结果，服务器最新版需由 Codex 实查；禁止生成虚假代码事实、假指标、执行状态或 GPU日志。

## 11. 四项强制正确性门禁（v0.5.0 新增；优先于前文存在歧义的约定）

本节不是消融方案，不新增训练模型或改动 KPF4 的三模块结构；它是正式训练 P0 正确性验收条件。保留 HOT2023 training 全量、validation 独立测试、SSTtrack_newenv、30 epoch、NFE4、逐 epoch 保存和 watcher。服务器实际源码优先核查，发现错误后最小修复、测试、复查真实调用路径；不得以伪代码或只新增文档通过门禁。四项为 G1 坐标、G2 全量、G3 视觉因果、G4 监督。先 CPU 数学/小样本与实际 native CUDA 验收，再独立 HOT2023 真实训练 preflight；运行中的真实数据 epoch 仍复核 G2/G3/G4。证据不够标 NOT_RUN/BLOCKED，不冒称 PASS。全部必要 preflight 通过、数据/权重/GPU 可用才启动正式训练。

### 11.0 基于实际源码的风险清单

聊天本地旧工程 v0.4.1（不是实际最新服务器版本）已读取以下真实实现，服务器重新检查：

- lib/utils/box_ops.py:grid_xy 为 (col+0.5,row+0.5) 归一化；iou_xywh/giou_xywh 名称虽叫 xywh，实际输入是中心 cxcywh；masked_mean 使用 x*m，mask=False 不能消除 NaN。
- lib/models/dmhst/tracker.py:decode_response 使用半格中心、offset 除以实际网格宽高，center.clamp(0,1)；predict 存在 width/height clamp(1e-3,1)。区分数学 decoder 与明确 inference 合法域处理，不得在 oracle/训练 target 上悄悄 clamp。context 仍读取 hist/hm，trajectory 分支实际消费历史；不能将旧通用 context 等同于 KPF4 消费历史，但 KPF4 要无此输入可运行，隔离旧 trajectory。
- lib/train/data/dataset.py:ClipDataset 预筛不足3搜索帧的 anchor；PairDataset target.clip(0,1) 与构造历史 GT；旧 sampler.py 只有 domain weights。训练器 seen==len(data) 只是总数检查，不足以证明每个 anchor 仅一次。旧官方 protocol 已拒绝 replacement，仍须独立核查集合。
- lib/train/actors/dmhst.py: response_target 由 visible 联合控制中心与 geometry，loss() 全时间步 stack mean；residual 和 full_state 已有组合语义。必须实际检查新 mask、变长 active batch、base/final codec 和可核验归约。
- lib/models/dmhst/layers/temporal.py: Cache(conv,ssm,tokens)；SelectiveStep 具 delta,A,B,C 与 causal conv、FP32 state；StreamingVisualSSM 有 prior read 与可选 current_read。核查正式 KPF4 实际启用、消费、反传和更新，不能因文件/类存在就认定时序学习完成。
- 已重读 [CSSTrack CenterPredictor.cal_bbox](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/models/layers/head.py#L130-L159)（blob 90d59703501fc8686157d65878f224d519e19bbf）、[DaSSP-Net CenterPredictor.cal_bbox](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/models/layers/head.py#L130-L160)（blob 1153a3a717bce2230505b36f88db7c288d2d99e3）：flatten score、idx_y=idx//feat_sz、idx_x=idx%feat_sz，center=(idx+offset)/feat_sz；有 GT score_map 可选选点。KPF4 保留半格中心 convention，不直接混用参考项目 offset readout，不将 GT peak 选点冒充推理 argmax。差异不表示参考项目自身错误。
- 已重读 [ODTrack.forward](https://github.com/GXNU-ZhongLab/ODTrack/blob/88c0a8e4b50faa8fe4e087f1f4b634dc78b6911d/lib/models/odtrack/odtrack.py#L41-L60)（blob b077f6464fd1ebf338e3539820346b67a03757d7）：传播 track_query 时确有 clone().detach()；这里只参考视觉 token 跨帧传递，不复制 detach。KPF4 的 clip BPTT 是独立设计，不说 ODTrack 采用 Mamba。
- docs/FOUR_GATE_SOURCE_AUDIT.tsv 记录 server_commit,path,line/function,evidence,actual callsite,status(already_correct/fix_required/not_applicable),diff,test ID。未运行的源码风险不能推断为 KPF3 AUC 偏低的真实原因。

### 11.1 G1：原图—搜索区域—响应场—最终预测框

实现唯一共享 box codec；训练/测试、base/final 与 loss 不得改变约定。checkpoint 写 image_coordinate_version、crop_coordinate_version、response_codec_version、grid_order、offset_origin、size_encoding、head grid/stride。旧 checkpoint 保留原行为，未版本化按实际代码确认，不默认迁移，测试/resume 版本不符报错。

1. 核查真实标注格式、mosaic/cube、0/1-based、xywh/xyxy；统一为 cube 连续 edge-origin、0-based top-left xywh；像素中心 i+0.5。source→cube→评测要求原始坐标映射且可逆；标签已在 cube 时恒等，不能见 mosaic 就机械除4/5。留存 raw annotation。
2. CropSpec 保持真实浮点 origin (l,t)、边长 L、output size S、flip 及版本；训练 target 与测试 from_crop 消费同一次实际 crop 的 spec。4.5 的 ceil side、continuous origin、align_corners=False；不混 OpenCV integer crop 的 (S−1)/2 或第二次 half-pixel shift。flip normalized u→1−u，逆过程只一次。raw normalized cxcywh b=(u,v,p,q)=((cx−l)/L,(cy−t)/L,w/L,h/L)。
3. Hf,Wf 来自实际 head shape，256/16 预期16×16=256，assert 实际 layout。CLS/template/band token 不是 search token。raster k=i*Wf+j，row=i 表示 y、col=j 表示 x，center g=((j+0.5)/Wf,(i+0.5)/Hf)。snake/column/reverse scan 后 inverse permutation，恢复 raster 才处理 head/loss/argmax。五通道按同一格索引。正例 center in [0,1) 时 canonical peak=(floor(v*Hf),floor(u*Wf))，精确边界选右/下格；显式 one-hot，不能凭 Gaussian ==1 判正；中心在外不得 clamp 后造峰。
4. R=[h,dx,dy,sw,sh]：h=2*heat−1，dx=u*Wf−(j+0.5),dy=v*Hf−(i+0.5)，sw=2*p−1,sh=2*q−1。geom support 内 |dx|,|dy|≤1且0<p,q≤1；支持外 geometry R_gt=0 是 neutral sentinel，不表示零尺寸（解码为0.5，该格无定位监督）。decode raw u=(j+0.5+dx)/Wf,v=(i+0.5+dy)/Hf,p=(sw+1)/2,q=(sh+1)/2。数学 decoder 不 clamp；输出有限正尺寸和合法域在独立明确边界检查。若基准已有 clip，按明确规则回原图后一次，ground truth 与 oracle 不加旧经验 1e-3 最小框或截断，不引入 fallback。若旧模型已有 projection，KPF4 的选择及实际影响需记录，不能为了 oracle 通过只在测试时 bypass production readout。
5. 原图 xywh=(l+L*u−L*p/2,t+L*v−L*q/2,L*p,L*q)，内部 IoU/GIoU 明确中心 cxcywh 或 corners；原图 evaluator 对 top-left xywh 正确转换。raw float 是 oracle/指标输入，标准整数导出另记协议。

独立 golden case（聊天端已用 Python Fraction 验算，非模型测试结果）：
l=100,t=50,L=320,S=256，原图 xywh=(193,133,40,20)，中心(213,143)；normalized cxcywh=(0.353125,0.290625,0.125,0.0625)；16×16 下 row=4,col=5,index=69，offset=(0.15,0.15)，size=(−0.75,−0.875)；正峰 R=(1,0.15,0.15,−0.75,−0.875)。decode 回(193,133,40,20)。若将相同 offset 直接代入整数 cell origin，x/y 各偏移−10像素，中心距离约14.14像素。只是错误构造示例，不声称现有 KPF3 有此 bug。

必须执行：
- G1.1 独立 mosaic tile 位置编码、真实三域官方标注叠图、标注坐标空间与尺度审计；不可用同一实现作为预期输出。
- G1.2 ramp image I(x,y)=a*x+b*y，像素中心解析值与 production grid_sample 对比，fractional origin、奇偶 L、四边 padding、flip twice；边界独立 bilinear 四邻域+zero padding；区分 in-bounds center mask 与 fractional bilinear support。
- G1.3 上述 golden 及 randomized 10000 合法几何 roundtrip；first/last、exact boundary、near0/near1、outside、thin box、w/h>1；独立非方 Hf=5,Wf=7 codec check 捕获 H/W 颠倒（不改 KPF4 结构）。FP64 理论及 FP32 原图常规尺寸≤1e-3 px 的编码/解码误差容差，按大坐标 ULP 事先声明；几何与 loss FP32，不用 fp16/bf16 做坐标；不是要求真实预测误差≤1e-3。
- G1.4 production target encoder 生成 oracle R_gt，经过 production response argmax+decode+map_back（不能 GT index 替代 argmax）；明确对所有 row/column/snake scan 验证 inverse permutation，base/final 共用 codec，raw 与整数导出分开比较。IoU 相同框1、分离框0、部分重叠手算。
- G1.5 train zero jitter/flip 与 OnlineTracker 同一 reference box 下同 CropSpec/pixels/mask；真实 OnlineTracker 注入独立 oracle response 仅检查几何；完整 GPU 模型另做正常推理检查，mock 不算网络表现。
- G1.6 每域真实 training 叠图：原图 GT+jitter box、crop+box、16×16 peak+offset、oracle 原图框、实际网络 base/final argmax 分开标注；不能把实际预测误差当 codec 数值误差。保存 audits/coordinates/cases.jsonl、summary.json（case counts/max/mean/p99/tolerance/pass）、overlays/。

### 11.2 G2：全量采样的独立集合、实际消费、实际更新三重账本

独立 enumerate 从审计过的 HOT2023 training 磁盘目录、完整 GT 与标注语义生成 E，不能从 PairDataset.pairs/ClipDataset.__len__ 或 actual sampler 反推 E，否则漏样本也可通过。key=(domain,sequence/target instance,real frame ID)，canonical stable encoding；不同目标同一物理帧仍独立样本。每个拥有合法过去模板且可提供监督的搜索帧成为一次 terminal anchor；首有效模板 frame template-only；明确 annotated absence 可监督，unknown/ignored 不造标签；短 clip 不漏。raw_total 与 eligible/template_only/no_earlier_template/unknown_or_ignored/decode_error 分类互斥守恒，序列无模板/坏图/标注异常列具体原因并按严重性阻塞，不静默删掉。

- 每 epoch 分别 Counter(plan)、Counter(actual actor 成功 loss/backward terminal anchor)、Counter(真实成功 optimizer update 窗口所属 anchor)。在真实训练 loop 记录 ID，不从计划/worker 预取冒充训练。terminal anchor temporal_valid&supervision_valid，至少合法 heat 监督（known_absent/outside 是负例、过大目标可 heat-only）；上下文 observation 另计 multiplicity。
- 要求三组 Counter 都等于 {e:1 for e in E}，逐域/序列核查，最后不足 batch/accum window 不能丢弃。seen_total=|E| 只是必要条件。missing、duplicate multiplicity、unexpected 都为0；无预期样本显示 NA 不报100%。
- 真正 AMP skipped optimizer step 的 backward anchors 不得冒称已贡献参数更新；捕获 scaler overflow 与真实 optimizer.step 调用。可安全重试则同一 accumulation window、同一 crop/noise RNG 回放（有限次数，清梯度，不推进 LR/step，不重复计消费），否则终止 partial；禁止静默丢窗口后发布完整 checkpoint。成功更新后才 scheduler step。success 证明 anchor 的 loss 进入成功更新窗口，不是证明每样本必有非零梯度。
- worker prefetch 不改变 consumed ledger；seed+epoch+sample ID stateless augmentation。保存 manifest/config/digest、sampler seed/epoch、optimizer/scaler/scheduler/RNG。默认精确 epoch-boundary resume，半轮中断从上一完整 checkpoint 重训，partial ledger 隔离；没有真正 cursor+累积/RNG 恢复验收不称 mid-epoch 精确 resume。
- G2.1 必须使反例 E=[a,b,c,d]、实际[a,b,b,d] fail（4样本但缺c重复b）；另外 length1/2/3、首帧无效、稀疏标注、短序列、max span、末尾不整除、相同序列名不同 sensor/target、absence/unknown；验证模板早于全部 search，每 clip 严格升序，无放回。
- G2.2 worker0/4、同 seed/epoch、重启 ID+augmentation 相同；跨 epoch 有 permutation（不强迫每个样本位置都变化）。G2.3 实际 real training 完整独立 inventory 与 loader CPU dry traversal，preflight 只能记 PLAN_PASS/LOADER_PASS，不能当已训练。G2.4 正式每轮实际 consumed+update 账本，故障注入重复、漏末批、bad collate、AMP skip 应拦截发布。
- 保存 audits/coverage/expected_anchors.csv、excluded_frames.csv、per_sequence_expected.csv、epoch_XXXX.json、可复核 anchor ledger（IDs/counts 或 compact bitset+map），expected_unique/planned_unique/backward_consumed_unique/update_committed_unique/missing/duplicate/unexpected/no_supervision/frame multiplicity/skip retry/manifest digest。先确认 epoch ledger 合格，再原子写 checkpoint、ready marker，watcher 只评 complete。确认为缺样重训，不能把部分模型标成完整权重。

### 11.3 G3：Mamba 真正利用跨帧视觉历史而非显式历史框、未来帧

区分 A 无标签泄漏、B 视觉历史对当前输出有功能影响、C 当前损失跨帧反传。三类正确性证据不是证明时序学习提升 AUC；所有干预仅少量固定样本的确定性单测/真实 preflight，不另训练消融模型、不做验证集对照。

- Visual context typed inputs 或严格 allowlist: z/current x + 对应 band mask/meta + previous Cache。禁止整批 labels、hist/hm、GT bbox/reference/trajectory embeddings、frame index、seq_id、CropSpec 进 visual context；旧 trajectory 兼容分离，KPF4 无 hist/hm 可正常跑。GT-jitter 仍间接决定 crop pixels，故限定为无显式历史 GT 条件，不能声称训练图像独立于 GT。测试仅初始化 GT，prev prediction 只用于 crop。
- 模板固定，Cache(conv,ssm,tokens) 每真实观察更新一次、传给下一帧；current/prior read 进实际 F/base/denoiser，不仅日志。train/test 用同 visual context，clip 内保留 BPTT，禁止每帧 reset、detach/in-place、全体冻结层 no_grad、内部全局 singleton state。当前 supervised noisy residual 合法送 denoiser，不能修改视觉记忆或写下一帧。逐步 DDIM 只读 context。
- 控制 z,x1,x2,x3 为独立输入；固定 band metadata/噪声/随机增广。prefix test 用 eval 或固定 stochastic RNG；gradient test enable_grad、真实 production forward。若一次 B*T forward 引入跨时间 BatchNorm 统计或未来 token 交互，检查并修复；不能仅以 causal flag 证明正确。
- G3.1 历史 GT 隔离：固定已经生成的 crops、state、noise，删除或替换 hist/hm、GT/时间 metadata，真实 context 的 F/base/next cache 必须一致；严格 API 拒绝额外字段也是输入隔离证据。改变当前监督 GT 会依法改变 r0/loss；给 denoiser 同一 noisy r_k/t 时才比较其输出不变。不同 GT 导致不同 noisy state 输出不是泄漏。固定视觉输入单独改变 diffusion noise/timestep/current label，cache 不变且后续 F 不变（不执行 optimizer）。不能要求改 GT 再重新 crop 的视觉输出相同。
- G3.2 未来隔离：真实生产 actor [x1,x2] 与 [x1,x2,x3]、替换 x3/其标签，固定前缀与 per-frame noise，比较前缀 F/base/cache/denoise；改变未来不能改先前。在线 evaluator 替换 t≥2 的 GT/validity（隔离测试，不改真实评测文件），同图像/init/random seed 预测、CropSpec、Cache、NFE 一致。tracker 仅 current image 和 init annotation，不接收后续 annotation/validity，也不根据其决定是否 track。
- G3.3 历史视觉敏感性：固定 z,x2，x1(A) vs x1(B) 为不同真实 training 图或明确不同视觉输入，同合法 shape/band；比较 s1(conv,ssm,tokens)、F2、R_base2、固定 r_k,t 的 denoiser 输出。至少实际 recurrent state 及其消费的预测路径存在可重复差异；相同 A 重复测 determinism baseline，预声明 dtype tolerance，不将容差作为推理 gate。随机网络差异不足以证明已学习有用历史；若无影响定位 reset/unused/slots，禁止靠随机噪声造差异。
- G3.4 跨帧梯度：真实 KPF4 在 t=2/3 取仅当前定位 base loss、final loss（分别记，不靠 earlier loss/aux），autograd.grad 到独立 x1 或早帧 feature、s1 cache tensors、temporal in_proj/x_proj/dt_proj/A_log/conv_weight/read/out 等。记录 None/zero/nonfinite/finite nonzero 与 norm。保证 x1 路径不经共享模板产生伪梯度；冻结参数不意味着阻断输入梯度。使用非饱和合法样本和多步实际状态；不要求每个参数每帧都非零（如零初始 state 下单步 A_log可零），但至少真实跨帧视觉梯度、实际 recurrent path 梯度、temporal trainable aggregate 非零有限；全断则阻塞修复。单元刺激和真实样本证据分开，不能人工伪造一次非零。
- G3.5 mixed lengths 与独立 clip 单样本同输入/相同归约及固定 noise 对拍输出及梯度；pad 改值/NaN 不进 forward、不改变 cache、不贡献 loss；A→B 和 B alone 同 init/seed，reset；warmup 临时 state/RNG。训练每 clip 独立，在线每 sequence/checkpoint 独立。
- G3.6 hooks 实际 context、temporal step、denoise 计数（空间 scan另计）。R 个真实 observation visual updates=R；训练默认每帧一次去噪（实际 cfg 若有额外调用先审计，禁止暗启 self-conditioning）；测试 denoise=4R。分别记录 batch hook 和 observation-level counts，denoise 前后 cache 不变，当前 F/real KV 共享同帧，contextual Z 不跨帧缓存。
- G3.7 套用真实三域和 mixed batch native CUDA 隔离 preflight，真实 backward/optimizer step，记录 temporal trainable 参数与 optimizer membership、gradient、参数 delta，至少有效 temporal 参数组实际变化；冻结 ViT 参数保持而 adapter input 梯度正常；跳 step 不冒充更新。pilot 隔离输出或完整恢复 model/optimizer/RNG，正式不用 pilot 权重。每轮抽取 gradient norm/state norm/actual update counts；若长时间定位梯度极弱，报告定位而非加经验阈值/历史框。

保存 audits/causality/input_contract.json、prefix_checks.json、history_sensitive.json（diff/determinism baseline）、cross_frame_gradients.csv、state_update_trace.jsonl、parameter_update.json、online_no_gt.json、真实 GPU 日志。不能以 state norm 或 loss 下降单独证明有效跨帧学习，更不能断言提升泛化。

### 11.4 G4：扩散监督、定位和掩码的一致契约

精确化 §4.6。一个生产 target encoder 返回 R_gt、heat、pos_peak、H、G、G_bg、raw_target、reason/counts；Actor/base/final/CRDMD 共用，不得各自重算 visible。H=heat supervised cells，G=合法 local geometry cells，G_bg=neutral geometry cells；G∩G_bg为空。band_mask=输入光谱通道，temporal_valid=真实 observation，spatial crop mask=几何采样支持，不是监督 mask；crop padding 不自动等于目标 absence，不启用 heuristic 筛选。

| 时间/标注类别 | Heat监督 | G local geometry | G_bg neutral geometry | 视觉状态更新 |
|---|---|---|---|---|
| 合法 positive，center 在内且尺寸可表示 | Gaussian，唯一明确峰 | abs(dx),abs(dy)≤1 | 支持外 | 是 |
| 合法 positive，center 在外 | 全背景，无峰 | 空 | 全 grid | 是 |
| 合法 positive，center 在内但尺寸超表示域 | Gaussian，唯一明确峰 | 空 | 空 | 是 |
| 明确 annotated absent | 全背景 | 空 | 全 grid | 是 |
| 真实 unknown/ignored，若明确允许 context-only | 无 | 空 | 空 | 是 |
| temporal padding | 无 | 空 | 空 | 否 |

center 外的正例优先按 out-of-crop 处理，即使尺寸超域；center 内而尺寸超域不得假造 geometry 背景。unknown 默认不采为 search；若实际合法 context-only，真实状态可推进但无监督且不是 eligible anchor。合法标注原始尺寸不得被截断造真值，明确无效不能变 negative。

1. H 上 R_gt heat=2*heat−1；G 上 dx,dy,2*w−1,2*h−1；G_bg 上 geometry 为0（neutral）；无监督通道有限 placeholder 0，不能用 unknown GT 计算后再 mask；无效标注 NaN 仅留 metadata。唯一 peak one-hot 定义 focal 正格，不能用 Gaussian==1，soft heat 为 fg/bg 权重。R_gt/R_base [-1,1] 同一 channel/grid；约定明确。
2. r0=(R_gt-stopgrad(R_base))/2，合法受监督通道 [-1,1]，mask 外 r0=有限中性占位0，防止 ignored geometry 经 noisy tensor 跨通道流入 denoiser；对受监督的 G_bg，r0=(0-base.detach)/2，不是直接0。unknown/pad 不调用扩散监督；heat-only frame 中无监督 geom r0=0（不是伪标签），不参与 loss。stopgrad 仅用于构造 residual target，base 条件/最终组合仍可微。r_k=sqrt(a)*r0+sqrt(1−a)*eps 可超 [-1,1]，不 clamp noisy state；clean residual x0 prediction bounded。训练和测试同 cosine alpha_bar/timestep/预测对象；75% uniform/25% actual NFE4 timestep grid 训练（实际 cfg 核查），推理 DDIM4 不能返回已经组合的 response 再组合。
3. R_final_raw=R_base+2*r_hat，只执行一次，R_final 合法域 projection/clamp 按 §2 明示一次，记录 preclip saturation 各通道及梯度。base_loss(R_base)、final_loss(R_final) 直接接各自完整 response，不能经 residual wrapper 重组合。真实 readout heat argmax；训练 GT cell IoU 若保留仅诊断，不能当 argmax，更不能说训练 x0 是 NFE4 OPE。
4. base/final 定位 focal on H、one-hot positive + soft background；L1 cxcywh/GIoU on G，5/2 权重按 §2。IoU 输入类型明确；合法误差边界 eps 不改变真值；不新增 background L1/GIoU 或隐式 clip。
5. residual diffusion MSE(r_hat,r0)：heat 用 H 的 heat/1−heat 软 fg/bg 权重，geometry 用 G 四通道，neutral bg 用 G_bg 四通道乘0.1。G/G_bg 先受 frame supervision 约束。空支持图连接的零（选空安全 sum 或明确 differentiable zero）；stat=num0 denom0 value=null/NA。使用 masked_select/where，并在 exp/IoU/MSE 前安全清除无效 NaN，不能算 NaN 后乘0；有效值非有限 fail。FP32 数值与 denominator。
6. 每真实有监督 observation 各项先按自身 support 归约，空支持按5规则0，再按所有真实有监督 observation 平均。整个 grad accumulation window L=sum(frame_total)/n_supervised_frames；累加 frame_total 梯度、AMP unscale、除真实帧数、grad clip、opt step；末尾不足窗口正确处理。统计各项 raw pixel/channel numerator/denominator 与 per-frame sum/count 两层，不能全局 pixel ratio 冒充 per-frame mean；zero-supervision 整窗口属于采样错误，阻塞，不 fake step。

独立 residual golden：G1 R_gt=(1,0.15,0.15,−0.75,−0.875)，R_base=(−0.5,0.1,−0.2,−0.4,−0.6)，r0=(0.75,0.025,0.175,−0.175,−0.1375)，base+2*r0 精确复原 R_gt；r_hat=0 回 base。已用独立 Fraction 算式确认，只证代数，不证网络预测。另测 neutral geometry R_gt=0, R_base≠0 的 residual 不为0。

- G4.1 六类 masks 独立 expected tensors 逐元素比较，混合 batch、极细框、exact0/1、large box、center outside、pad/unknown；H/G/G_bg counts，G∩G_bg=空，所有监督 mask 在 pad/unknown 为0；heat-only 合法峰不造 geometry。
- G4.2 zero/oracle residual、组合调用次数 hook、stopgrad scope（r0 对 base 无梯度，final loss 对原 base 有梯度，未饱和区验证）、值域和 saturation；MSE 残差对象与定位完整响应分开。
- G4.3 固定 r0,eps,k q_sample 独立公式，cosine alpha indexes 0..T−1；实际 DDIM time 单调、最后一步 clean residual 与独立公式逐步对拍；oracle scheduler 不算网络性能，实际 native CUDA GPU 网络另测 NFE/finite/calls。
- G4.4 masked target 改值/NaN、加入 pad/unknown 不能改变 supervised loss/gradient；在 raw prediction loss 层改变 masked logits 无对应直接梯度（网络共享特征可有间接影响，测试隔离 raw outputs）。active negative heat 有梯度、geom invalid 的 L1/GIoU/geom diffusion 直接梯度0，neutral bg geometry 仅 diffusion 梯度；noisy r_k 占位固定、不能通过其它通道泄露 ignored GT。
- G4.5 实际 production actor mixed lengths/三域，六类真实不存在者 synthetic 独立标记。独立手算 loss、小张量 denominator 对拍；同样本/固定 noise/固定随机运算，完整 batch vs 分 microbatch/末尾不足 accumulation 的 loss/grad/step/delta parity，容差事先声明；有 batch norm 天然差异先测归约再真实 train-mode 含义，不放大容差掩盖错。真实监督参与 optimizer，不能重复统计。
- G4.6 weighted frame sums/counts 重构 total，NA 非伪造0均值；从同次前向统计，不重跑冒充；检查 G3 隔离继续成立；真实三域 GPU 定位、扩散梯度、更新有限。pilot loss 下降不能证明泛化。

保存 audits/supervision/mask_truth_table.json、oracle_response_cases.json、diffusion_scheduler.json、loss_reduction_parity.json、gradient_mask_checks.csv、loss_accounting.json、实际 heatmaps/（GT/base/final/geom support；training x0 与 DDIM4 分开）。每项含 case_id/expected/observed/error/tolerance/result/source commit。

### 11.5 验收顺序、失败隔离与真实运行报告

新增可执行 test_kpf4_coordinate_contract.py、test_kpf4_full_coverage.py、test_kpf4_visual_causality.py、test_kpf4_supervision_contract.py；scripts/audit_kpf4.py（建议入口，先确认实际 CLI，不能创建空 tests 或 default synthetic 通过真实 gate）。

检查 server commit/active experiment → source audit → CPU property/golden/negative tests → 真实 HOT2023 training 磁盘 manifest 独立 inventory & loader traversal → native CUDA 真实三域及 mixed clip 单步/少量更新（隔离输出） → 汇总 G1~G4 → §9 正式启动+独立 watcher。失败先最小修复实际 bug，在同测试输入、noise、manifest 上复查所有相关 gate；禁止同时改变 architecture/hyperparameter 掩盖错误。每正式 epoch G2实际账本及 G3/G4运行契约通过才发布完整 checkpoint；异常留 partial、最近完成权重与失败 case，按明确 resume 恢复。

输出 audits/four_gate_report.json + docs/KPF4_CORRECTNESS_REPORT.md，列 gate、preflight_status/runtime_status、commit、test 命令/退出码、cases_run/passed/failed/skipped、expected/observed、artifacts、blocker、时间。状态 PASS/FAIL/NOT_RUN/BLOCKED，不以源码存在冒充通过，计划/loader-only 是 G2 子验收，未有真实参数更新完整 epoch 前 runtime NOT_RUN。环境/外部权重/GPU 缺失如实阻塞。所有产物私有保存。不要做消融、另起模型、validation 调参或复用旧 run 目录。报告真实 bug 路径、codec误差、coverage missing/duplicate/update ledger、跨帧梯度、mask/loss对拍、实际进程 PID/路径；没有证据不得给数值。

## 12. 训练/测试数据加载专项：统一 HSI 数据源、独立 Loader、逐序列 OPE（v0.5.2）

本节补充 §4 与 §11；§13 修订原生通道、同域 batching 与 DSSAB 的伪彩交互输入，其余 KPF4 SCTM/CRDMD、损失权重、采样/裁剪约定、G1–G4 门禁保持。新增 G5 数据加载一致性验收。实际服务器源码先审计并最小修复，已经正确实现则保留；不要把文档建议的 API 写成无调用空壳。训练数据 physical training、独立测试 physical validation，全部三域；正式不另设验证集、不调用训练 val loader、不启用伪彩依赖或根据 validation 数据拟合预处理。除真实必要的评测初始化 GT 外，后续 GT 永远位于 evaluator 端，不进 tracker。只交付一个 KPF4 正式 run，不新增消融。

### 12.1 真实参考源码及继承边界（固定 commit）

新增 docs/SOURCE_AUDIT_DATALOADER.tsv，列 repo,commit,blob,path,lines,observed behavior,adopted design,actual callsite,test/outcome。以下均已读取对应实际内容；不将它们统称 HOT2023 完整实现。

| 参考文件 | 事实与 KPF4 使用边界 |
|---|---|
| [CSSTrack base_functions.py L27–100](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/train/base_functions.py#L27-L100), blob 06b980b3f0ee8ad767569fee58341efb5f1194ec | names2datasets→TrackingSampler/processing→LTRLoader；train 使用 samples_per_epoch、drop_last=True、stack_dim=1，并构造 val loader。学习职责分层，不复制采样截断、drop_last、额外 val。此为 HOT2020 分支。 |
| [DaSSP-Net base_functions.py L100–110](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/train/base_functions.py#L100-L110), [L155–184](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/train/base_functions.py#L155-L184), blob 4527e0e35fb2e17693a3756daf9ca21054e60fac | 显式构造 VIS/NIR/RedNIR HSI3D，有三域组合分支，LTRLoader 固定样本数、drop_last、可关闭 val。参考三域 Dataset builder；不复制私有绝对路径、重复配置域、固定抽样或伪彩依赖。 |
| [DaSSP-Net HSI3D](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/train/dataset/hsi3d.py#L86-L195), blob 417f69bfe69f0c3baa969b78bc91a335f9f220de | get_sequence_info/get_frames、逐序列标注、mosaic 16/25、RedNIR 截最后一带，原生 PNG 与对应 FalseColor JPG 拼接。参考按真实 frame ID 取数据、三域解码；保留原始位深，不照搬 minmax→uint8 或拼接 JPG。 |
| [HyperTrack train base_functions.py](https://github.com/supertyd/HyperTrack/blob/dfec0fbb02a0435a3620daf390a27c8a3739cbfc/lib/train/base_functions.py#L27-L116), blob 1c380253bd777073b376b5767e0a7b1eb302f41a；[Whisper dataset](https://github.com/supertyd/HyperTrack/blob/dfec0fbb02a0435a3620daf390a27c8a3739cbfc/lib/train/dataset/whisper.py#L110-L185), blob c20fdbc9335a41acbd6e621f878af96cd70cb1c2 | Whisper、HSI_loader、独立域根、get_frames/annotation；读到版本只返回 train loader，val 构建被注释。参考直接原生输入和无额外 val loader；实际分支选择/标签规则必须复查，不将其单域训练配置声称三域混合。 |
| [HoTMoE train base_functions.py](https://github.com/supertyd/hotmoe/blob/ed43b0dd03fd1643d5fd136d6c1f95aeb5b27d04/lib/train/base_functions.py#L100-L190), blob f609ffc4c81d83082a191add79e952219cd8fec8；[HSI3D](https://github.com/supertyd/hotmoe/blob/ed43b0dd03fd1643d5fd136d6c1f95aeb5b27d04/lib/train/dataset/hsi3d.py#L30-L175), blob 1e39bc147578cf4c87f0b2a68f98bc70923248f2 | 训练/验证与传感器模态 split registry、RGB/HSI 文件对、4×4/5×5 解码；参考显式域/分割与配对检查，不复制路径替换、独立排序假设、伪彩拼接和量化。 |
| [CSSTrack LTRLoader](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/train/data/loader.py#L76-L197), blob e48c03ce3cf9b67dd515816ae34ad557a0e4d512；[DaSSP-Net LTRLoader](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/train/data/loader.py), blob c70ac5d6484a368ed6564486f39b1db86a97a34f；[HyperTrack LTRLoader](https://github.com/supertyd/HyperTrack/blob/dfec0fbb02a0435a3620daf390a27c8a3739cbfc/lib/train/data/loader.py), blob 5855794f4777d481c3accd1b3d759a9f6f2339bb；[HoTMoE LTRLoader](https://github.com/supertyd/hotmoe/blob/ed43b0dd03fd1643d5fd136d6c1f95aeb5b27d04/lib/train/data/loader.py), blob 56747628663a9fb82e346a4985e6a1b9bd0715f0 | stack_dim=1 负责时间维与 batch 组织；通用 list collate 使用 zip(*batch)，变长 list 有截断风险；KPF4 明确 batch-first + mask，使用现代 PyTorch API，不复制旧私有 shared storage/旧 collections API。 |
| [CSSTrack HOT2020Dataset](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/test/evaluation/hot2020dataset.py), blob 157eb1517ddb77218eafdc44ad0e7b4bc2e607e0；[Sequence/SequenceList](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/test/evaluation/data.py), blob 52d0d28ce50b70611785329d427f268454044134；[evaluation datasets](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/test/evaluation/datasets.py), blob d5db1c260f8c666dd62713ee31e55d32b4fb225d | sequence 级 registry、frames/path list、ground_truth_rect、init_info。仅参考 OPE 对象组织，不用其 HOT2020 名单代替 HOT2023。 |
| [HyperTrack Whisper test registry](https://github.com/supertyd/HyperTrack/blob/dfec0fbb02a0435a3620daf390a27c8a3739cbfc/lib/test/evaluation/datasets.py#L9-L44), blob 50a4a2490e7a052965852f18ce23f2547f9b88f5；[whisperdataset.py](https://github.com/supertyd/HyperTrack/blob/dfec0fbb02a0435a3620daf390a27c8a3739cbfc/lib/test/evaluation/whisperdataset.py), blob e3e911acf44e1a66ed0b0e19f33015fd5c352247 | NIR/VIS/RedNIR 各自 SequenceList、GT、顺序 frames，参考三域独立报告及联合评估。 |
| [HyperTrack evaluation tracker L137–148,291–300](https://github.com/supertyd/HyperTrack/blob/dfec0fbb02a0435a3620daf390a27c8a3739cbfc/lib/test/evaluation/tracker.py#L137-L148), blob 020594905bf4419cb11ad4f477c2c1af19d9e9b5 | 逐帧 read/track，当前循环只显式添加 previous_output；_read_image 用 IMREAD_UNCHANGED，但根据 tracker 名选5×5或4×4。KPF4 用 FrameRecord sensor schema 而非模型名决定解码。 |
| [HoTMoE Whisper test dataset](https://github.com/supertyd/hotmoe/blob/ed43b0dd03fd1643d5fd136d6c1f95aeb5b27d04/lib/test/evaluation/whisperdataset.py#L28-L48), blob cd93e6ed3255d51318e0ea51cd315bf36260189c；[eval tracker L165–180,315–323](https://github.com/supertyd/hotmoe/blob/ed43b0dd03fd1643d5fd136d6c1f95aeb5b27d04/lib/test/evaluation/tracker.py#L165-L180), blob 09d5bcd67facab5256bbe943aa71d7e0bcd817f4 | 配对 falsecolor/raw frames；该公开测试读到版本以 VIS 路径替换与默认 X2Cube，不能称原样适配三域。逐帧 wrapper 显式给 info['gt_bbox']，不复制此字段。 |
| [CSSTrack eval tracker L137–149,316–324](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/test/evaluation/tracker.py#L137-L149), blob a02550501ed21cd5224365fa500f0ff899781349；[DaSSP-Net eval tracker L143–159,293–300](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/test/evaluation/tracker.py#L143-L159), blob 9b4f2815eb7702be0328760e8eec95ad809494e6 | generic wrapper 给 info['gt_bbox']；CSS 此版 reader 固定4×4；DaSSP generic reader RGB/RGBD，未核实其专用 HSI 测试入口，不将 generic reader 说成三域有效实现。wrapper 传GT不代表模型实际消费GT；KPF4 严格隔离。 |
| §1.2 各 repo lib/test/evaluation/running.py | run_sequence/run_dataset 和 sequence 级多进程。只允许不同独立序列并行，绝不按同一序列帧并行推进 model。默认独立评估 GPU 单序列依次处理，资源充足再按 sequence 粒度明确分配。 |

本地旧 v0.4.1 已查：lib/data/manifest.py 以 glob/natural sort 并按 GT 行顺序对齐、可加载 explicit frames，但仅检查数量并强制首帧有效、所有 GT finite；split 过滤虽在路径读取前，但 protocol/audit 会全 manifest 读。scripts/build_manifest.py 生成 frames_glob；lib/data/protocol.py 从声明 GT 文件名扫描，无法仅凭此证明帧级覆盖、坐标/ID 对齐；lib/data/hsi_reader.py 以 manifest 选择格式、band_order 与位深，已有 train/test 共用优势，但 DataCube 缺乏独立 reader version/hash 契约，且 invalid band NaN 在 mask 前整体检查。PairDataset 重复解码同一模板，训练 loader 是普通 DataLoader。lib/test/evaluation/runner.py 逐序列、按 valid 计分、可记录 skipped；OnlineTracker 初始化过滤 boxes/gt/valid/absence，但仍将 sequence 字典/paths 保留并构造 box history。均是旧版事实，不推断现行服务器有这些问题。先看实际版本，保留真实已正确的代码。

### 12.2 公共数据目录与入口：一个真值清单、两个独立访问视图

lib/data/ 保留为公共源：
- protocol.py：正式 split 策略、物理目录根校验、manifest immutable 校验；manifest.py：FileIndex、序列/实例索引、raw frame IDs、标注对齐、版本、dataset fingerprint；新增 records.py（或现有同职责实现）定义 SensorSpec、FrameRecord、SequenceRecord、AnnotationRecord；hsi_reader.py 唯一 decode；processing.py 唯一 crop/box transform。
- lib/train/dataset/base_video_dataset.py & hot2023.py 暴露 get_name/get_num_sequences/get_sequence_info/get_frames(seq_id,frame_ids,anno=None)。读取 training-only annotation view 和 frame records；get_sequence_info 返回 bbox、annotation status、真实 frame IDs（审计），不假设 visibility=valid annotation。get_frames 严格按 requested IDs 返回 raw decoded cube、band_mask/meta、真实标注；不得由 loader 内重采样或默认转RGB。
- lib/train/data/sampler.py：full-anchor causal clip list；processing.py：离线 jitter、crop、标签编码输入；transforms.py：clip 同步；loader.py：显式 collate + epoch sampler + workers；base_functions.py：build_dataloaders 构造 training loader 返回真实调用者，不创建 val loader。
- lib/test/evaluation/data.py：EvalSequence/SequenceList (ordered FrameRecord refs, sequence key, init policy, annotations for evaluator only)；datasets.py：注册 hot2023 或 hot2023_validation，别名按真实配置，未知名称报错；hot2023dataset.py：validation 的三域 adapter、get_sequence_list；tracker.py：evaluation wrapper 只取 init box、current DecodedFrame，调用 lib/test/tracker/dmhst.py 的实际 initialize/track；running.py/runner.py：sequence 调度、结果、metric；旧 CLI 保持兼容，不能两套重复读取。

共享底层记录不意味着 train/test 共享整份 label dictionary。训练进程和 Dataset 只 materialize 训练索引/训练标注；validation 的全量 annotation/path audit 在隔离的预检/评估进程由 evaluator 完成，不供 model/trainer。训练可核验完整 manifest fingerprint/公开 protocol 摘要，但 train builder 不把 validation 样本拼进 dataset、normalize fit、采样、loss、scheduler/best 选择。评估同一个冻结 manifest 的 validation 视图；实际配置只声明两个物理根角色 training、validation（代码若用 train 别名映射，禁止将 validation 当 val loader）。不要将整个 validation 像素数组提前缓存到训练进程。原来的 protocol 全目录审计可独立运行，不能为了隔离而删除 necessary cross-split audit。

### 12.3 文件枚举、真实帧编号与模态读取规则

- 用户指定 HOT2023 根通过本地 environment/settings/CLI 路径注入，resolved YAML 记录；不复制他人绝对路径，不猜当前 server layout。物理 training/validation 下三域 root 实际枚举，发现 HSI-VIS、HSI-NIR、HSI-RedNIR 或其他命名必须核实；raw PNG 和 FalseColor JPG 是同一观测的不同表示，本轮正式 KPF4 将已验证官方 FalseColor 作为必要配对输入；不可当独立目标样本计数。若缺失或不能配准，完整报告并阻塞训练，不通过丢样本、复制或默默生成代理来绕过；见 §13。若真正标注只存在 companion 树，记录原始映射证据并以真实 track ID 对齐；不直接 string.replace 或把 frame basename 作为全局 ID。
- 保存显式 FrameRecord 表而非运行时每次 glob：split, domain, sequence key, target instance, actual frame ID/token, normalized relative raw image path, paired official FC path, gt row/index, source H/W/dtype/layout, declared cube H/W, sensor_spec_id, annotation status。自然排序仅用于发现候选；真实官方 numbering/schema 决定 frame→GT row 映射，检查 ID 缺口、重复、mixed extensions、隐藏文件、前导零、GT 文件 delimiter/空行/异常。GT 无帧编号时，按官方 frame indexing（如确证 0001 起）验证完整有序映射；数量相同不能证明对齐。不可丢一帧同时移动其余 GT，也不可自动复制填补帧/标签。物理路径相同但相同图不同 target 分开计；不同域同名序列唯一 key；符号链接 resolve、split containment、重复路径/decoded hash 审计沿用 §4/11。明确声明原始有效/absent/unknown 分类，读者不从后续标注推断模型可见性；真正没有合法测试首帧时按已核证明 protocol 处理并报告，不自动丢头或从后面挑一个 GT 冒充 first-frame OPE。
- 对照目录独立扫描所有 raw image/annotation 文件（不从 manifest entries 反推，通过 audit layout 已核验 include/exclude 规则），列 images_without_annotation、annotation_without_image、unexpected_file、ambiguous_mapping、duplicate_id、path overlap、missing domain。审计 discovered/declared 逐序列、逐 frame ID 集合相等；原始错误不能因只取交集得到成功。固定 inventory、原始 GT hash、每帧 raw hash/decoded hash（在全量预检）、sensor descriptor hash、normalization hash，记录 manifest digest 和数据状态；正式每轮只核验冻结契约/文件变更，不重复全盘 hash 造成无谓 I/O；检测变化立即停止或重新审计，不默默混用，所有 CPU cache key 带 dataset/decoder/version fingerprint。
- SensorSpec 显式定义实际 layout、tile row/col、band pixel offsets/ordering、有效带、dtype、value_scale/value_offset、known physical wavelength flag、coordinate transform。在参考 HSI3D 中 4×4 VIS，5×5 NIR，4×4 RedNIR 截掉末一带；本服务器需要实际确认。不得因为图像形状或模型名猜布局；不对 RedNIR 自动切首/尾、伪造波长或用重复波段补缺失。Mosaic 保留 raw integer bit pattern，先拆到 native cube 再按已证数值尺度 normalization、float32、保持原生 C。原生 cube 支持 npy/npz/mat/tif 等仅当实际格式已确认，不默认隐式猜 CHW/HWC。图像读取后检查位深（PIL vs cv2 IMREAD_UNCHANGED 可对拍）、单通道 mosaic、frame dims、tile divisible、valid band finite，原生 HSI 禁止 jpeg 与 RGB BGR 转换、逐帧 minmax 到uint8 改变光谱统计；官方 FC JPG 单独读取并明确 BGR→RGB。无效 band 非有限 sentinel 必须在实际运算前 mask 清零；有效 band NaN/Inf fail。源注释若明确物理单位，保留数值单位；未知 meta 只标 unknown+ordinal。归一化采用同一已经冻结的 native scale 或训练拟合统计，严禁 test 全集估计或为每域临时换数值域。
- 唯一 decode(FrameRecord,SensorSpec,FrozenNormalization) 返回 DecodedFrame(cube[C,H,W] float32 contiguous CPU, paired_fc[3,H,W], band_mask bool[C], band_meta[C,2], raw/cube shape, frame/SensorSpec ID)。不接收 GT、crop ref、seq future images；返回记录仅图像元数据，不含标签，训练/测试 Decode 调用同对象（不是 train_reader/test_reader 两份复制代码）。前后两个调用入口对同一物理训练帧用同 decoder（仅 parity 测试，不将训练帧当正式测试）在无 augment 前逐元素、mask、meta、dtype、shape、hash 一致，normalization/coordinate version 和 checkpoint 一致。若 backend 不同，仅在独立 pixel parity 证实等价后允许，默认单 backend 每格式。
- 预处理区分 decode、crop、normalize 的实际顺序（本设计 native 固定尺度在 decode 中；augmentation/crop 之后零 padding 保持；ViT 特定 normalize 仅适配器）。train jitter/flip 与 test prev-pred crop 不同，但底层解码、normalization、crop geometry codec 共用。CPU float32，传到 device 后 autocast 只在模型合适部位，不能在 loader 内半精度压缩高光谱原值。

### 12.4 训练 DataLoader：LTR 风格职责，适配原生光谱变长 clip

生产链：training manifest view → HOT2023 Dataset → FullCoverageCausalSampler（实际 clip IDs）→ get_frames → shared HSI decode → processing/crop/clip transform → KPF4Collate → DataLoader CPU → main process H2D → Actor。

- 可沿用 LTRLoader interface 的 training/name/epoch_interval 等职责，但不照搬 stack_dim=1 或旧递归 zip。现有 KPF4 明确 batch-first：
  template_hsi [B,C,128,128]，search_hsi [B,T,C,256,256]；template_fc [B,3,128,128]，search_fc [B,T,3,256,256]；T≤3 且 collate 统一到3；C=15/16/25，同一 microbatch 域一致；
  template_band_mask [B,C]、search_band_mask [B,T,C]；
  template_band_meta [B,C,2]、search_band_meta [B,T,C,2]；
  temporal_valid [B,T]、raw_normalized_targets [B,T,4] + supervision masks、crop spatial support 若实际需要；
  audit sidecar: sample_id, terminal anchor_id, seq key, actual source frame_ids, crop specs/transform versions；与 typed model inputs 隔离。
  template 对 clip 只读/裁/augment 一次，不为每个 search 重复读文件或复制 tensor 到 T 维。短 clip 右 pad；人工 pad pixel=0、band mask=False、temporal_valid=False、label placeholder 有限，真实 observation 的 band mask 始终有至少一带。pad 不进 model；若 temporal mask 与 band mask 逻辑冲突 fail。actor 按 §11 active gather/scatter，不用 reshape(-1,...) 把 padding 当真实帧。collate 返回每条实际 ID，不用 zip(*variable lists) quietly truncate；不能按 domain 分 batch 漏样本。
- 生产 sampler 只对合法 terminal anchor 做 full epoch shuffle WITHOUT replacement；按真实 domain/schema 组织同域 microbatch，域内无放回打乱，再全局打乱 batch 顺序；用 batch_sampler 时不传互斥的 batch_size/sampler/shuffle/drop_last，batch_sampler 自身保留尾批；no replacement、no max_batches、no data_fraction、no fixed SAMPLE_PER_EPOCH、no validation loader。预检小样本明确 debug 独立目录。独立 inventory 与 §11 G2 三账本 audit 沿用。worker error 显式 frame/seq/domain/path cause，不用随机 retry 另一个样本。短 clip 协议与有效标签分类不因 collate 变化。
- workers 初始4（实际可配）、pin_memory=使用CUDA、prefetch_factor 初始2（仅 workers>0）、persistent_workers 默认先关闭，除非已经实现无泄漏 epoch propagation/stateless RNG 且复现测试通过才开启；workers=0 不传 prefetch_factor/不启 persistent；main process H2D non_blocking 仅 pinned tensors，不能在 Dataset/worker 内 CUDA、创建模型或传 GPU cache。使用 PyTorch 当前环境公开接口；opencv threads/Omp CPU限额由现场核验设定，避免多进程过度线程。磁盘读取采用 context manager 及时关闭 PIL/npz/mat等；barrier/worker exit/timeout 安全，worker失效终止并报告，不死循环。
- seed/epoch/anchorID/purpose 确定性随机数（stable hash）；worker init 按实际数据防全局随机影响，num_workers=0/4、persistent off/on 的采样+增广/Decode 一致测试（后者仅启用时测试），重启按 §11 epoch ledger。训练每个 sample 的噪声由明确 torch RNG，不把 DataLoader worker scheduling 当成模型随机条件。所有实际 tensor contiguous；collate dtype/shape assert，审计 metadata 不移动到 GPU 或拼到网络条件。
- 性能仅作为 engineering preflight：记录 disk decode/crop/augment/collate/queue_wait/H2D/forward/optimizer，worker CPU RSS、/dev/shm、host pinned memory、GPU mem。batch4/T3/NIR25+FC3 float32 下仅两种表示的 template+search 约22.75 MiB/clip，4 clips约91 MiB/batch；workers4×prefetch2 队列最多约728 MiB未计 overhead 和 worker 本身数据、GPU等，实际以 RSS、SHM和峰值测量。不盲目增大 workers/prefetch，不为速度牺牲覆盖或精度。CPU decode cache 默认关闭；若需要，先做 bounded per-worker byte-size LRU、key=(raw frame identity, decoder/version/normalization fingerprint)，value 未增广 native cube/mask/meta immutable；禁止缓存随机 crops、targets、future GT、跨 split 未隔离或 stale normalization。返回时 copy/不可变以防 in-place 增广污染；不要将全数据集载入内存。训练和评估进程的缓存与资源预算独立。
- experiment YAML 采用现有 schema 严格检查，建议 DATA.ROOT/PHYSICAL_SPLITS/DOMAINS/DECODER_VERSION/NORMALIZATION/LOADER 项（实际项目命名一致即可），train workers4、pin memory、prefetch2、drop_last false、batch4/accum4，明示 physical/effective batch；不引入失效或重复配置。每个 resolve 配置实际被读取，不得根据外部 model name 自动选择 sensor。worker 数、资源限额调整只属于工程吞吐测量，不是额外模型消融。

### 12.5 测试加载：SequenceList + Sequential Online Frame Stream

生产链：validation manifest view → HOT2023ValidationDataset/SequenceList → run_dataset/run_sequence → 首帧 decode + init GT → 当前逐帧 decode + tracker.track(frame) → float xywh → evaluator 独立 GT & valid → success/precision/FPS。

- 数据集 registry 返回完整 validation 三域 SequenceList，顺序确定、unique target key；可单域分析但正式每个 checkpoint 必须覆盖全部三域。dataset_filter/seq_idx 只允许独立 debug，不能将单序列或某域输出冒称全量。官方87序列/28330计分帧只是早期截图值，实际由当前 manifest/metric policy 独立验证，不硬编码为真。
- evaluator 独自拥有所有 annotations；init_info 仅给合法第一帧 bbox（显式原始→cube映射）；OnlineTracker.initialize(decoded_frame, first_bbox) 建立模板与空 Cache，不能接收 SequenceRecord（含整个 GT、path list）或用 blacklist 删除几个已知键后传未来信息。允许 frame source 的需要由 runner 内 iterator 维护；tracker.track(decoded_current_frame) 只需当前帧及 image-only metadata；真实 frame_id 仅顺序断言，不进 model embedding。不要向 info 注入 gt_bbox、ground_truth_rect、visibility/absence、future crop。测试不传 expected box 或历史 GT；前一预测或视觉 cache 仅按 §4/11 规则。每个真实 frame（即使 GT invalid/absent）仍读、track、保存一条预测；不以标注过滤实际跟踪状态。缺帧/坏图/非法 init/预测 NaN 显式 fail + partial，不能用 last box 或 GT 填充然后计分。若某序列没有 scoreable frame，明确计分不可用、实际跟踪完成状态分开；保留所有序列与实际帧计数，不用 skipped 隐藏。
- test 不用训练 LTRLoader、clip sampler、shuffle、jitter、random flip、band dropout、batch of consecutive frames。默认 single sequence / batch1 / ordered streaming；可用有界 CPU read-only image prefetch 队列以提升 IO，默认先关闭直至 parity 测试通过；prefetch future bytes 到 CPU 不等于网络可读未来帧，必须只释放 current record，不预先网络 encode 多帧、不允许状态提前 update。内存 O(one sequence state + bounded buffer)，不全序列 preload GPU；实际 frame order 与 manifest exact ID trace 核对。
- 严格 sequence reset: template, previous prediction, Cache, per-seq RNG、timing；同一 process 加载不同 epoch 时重新 instantiate/load strict saved cfg，缓存不跨 checkpoint。可以复用同一模型权重做多个序列，但每序列 tracker state 新建或 reset。初帧输出按 benchmark 协议，单独标注 initialization/non-scoreable；除首帧外每步实际4个 denoise/一次 state update。评估依 §7 原 metric policy、原始浮点权威预测与协议导出区分。
- 默认 eval process 独立 GPU 与 train，CPU workers/threads 分开限额。可并行独立 sequence（各自 tracker/state/RNG、device assignment），同一序列严格顺序单 worker；不用多个进程随意抢同一 GPU、继承 CUDA 后 fork。GPU model 初始化在指定 owner process；CPU read workers 不持 GPU state。首轮先实现可靠 sequential，不为了高 FPS 改评测协议。测试配置本地 frozen CHECKPOINT cfg/normalization/layout/coordinate version，NFE4，评估 seed 稳定由 domain/sequence/target key 生成，绝不读取训练中可变 YAML 作为当前模型参数。
- watcher 接到完整 checkpoint+ledger+ready marker 后运行完整 SequenceList；事务化 per-seq result (frame_id list/hash, float bbox, times, checkpoint hash, manifest hash, codec version, completed state)；partial 不能参与最终 aggregate。若支持中断恢复，已完成序列身份/hash/count/schema 严格匹配才跳过完整序列；未完成从首帧重跑，不能只从最后预测框继续（Mamba state/RNG 依赖前缀），除非明确实现与验证完整状态恢复。总 expected sequence/frame IDs 与 actual predictions 集合、顺序、数量一致才 publish .complete/epoch csv。评估计分有效帧单列，实际推理帧数和可计分数不同。保证相同序列和 seed 在不同 eval order/worker scheduling 下结果（确定性设置和事先容差）一致。FPS 分 read/decode, crop/preprocess, H2D, model+DDIM, map-back, wall; 若 prefetch 重叠，分别记录 service times 与真实 per-seq wall FPS，不能相加或把排队时间隐藏称 E2E。

### 12.6 G5 强制数据加载验收（与 G1–G4 配套，不是模型消融）

新增 tests/test_hot2023_index.py、test_hsi_decode_parity.py、test_ltr_collate_contract.py、test_ope_stream.py（可复用已有同职责测试，实际调用生产入口）；scripts/audit_kpf4.py 增加 G5 子项，真实数据/真实 GPU 和 synthetic fixtures 标记不同。必须实跑、保存实际 test case/expected/observed、退出码及源码版本：

- G5.1 物理目录→dataset frame index 对账：真实 training/validation 三域全量独立扫描、所有 raw frames 解码检查、GT 与 frame ID 对齐、序列/target collisions、raw/decoded duplicates。负例 fixtures：相同数目但错 frame ID、missing middle frame、prefix zero、同名域、错误拼 companion、坏图、不合法 mosaic、假文件扩展名、first frame invalid、未知 annotation。数量相同但错位必须 fail。已核实 non-contiguous 官方 ID 不人为拒绝，按明确 mapping 保留。
- G5.2 Decode bitwise/reference parity：用独立 tile 元素位置编码和 uint16 >255 值（比如 1024,4095,65535）、RedNIR15/VIS16/NIR25 各自真 band order/mask、原始 dtype/spatial dims；与源码参考 tile extraction 逻辑数值对拍，明确保留浮点/native vs 原项目8bit差异；实际至少三域 frame 走 train get_frames 与 eval frame stream 的真实 shared reader（只为 parity、非将训练帧参与正式测试）比 raw/native/mask/meta。invalid band sentinel、constant band、NaN 有效带错误、异源 dtype；训练/test crop geometry 用 G1 同 spec 对拍。若有实际缺损/discordant data，报告并阻塞必要 gate。
- G5.3 Loader contract：三域分别使用真实同域 batch（故意混域须 fail）、1/2/3 search 长度、最后不整除 batch、padding mask、template one decode per clip、字段 dtype/shape、IDs/GT/index、worker0/4 同 epoch crop/aug digest、DDP/non-DDP 仅测试实际启用；G2 完整 loader dry sweep planned/actual consumption 区分。检测 collate zip 截断、worker 替换样本、mask 被 RGB transform 弄错。统计实际 CPU/RSS/prefetch、文件句柄及 worker exit，不强制某个未经测试的速度目标。
- G5.4 Test stream contract：真实 OPE wrapper + 已知 synthetic stream/mock prediction 只验证 IO/坐标；actual production CUDA model 再按三域真实连续帧验证，不把 mock 性能当结果。完整 frame IDs 包括 ignored GT 帧，shuffle/跳帧/重复/重排一律失败；未来 GT poison test、替换 future image 不改变前缀、sequence order reset/warmup/RNG；prefetch off/on 和 eval workers（仅实际启用时）pred+state+IDs parity。测试不构造 train loader；checkpoint 初始化时 schema mismatches 可复现失败。
- G5.5 两进程端到端真实训练 preflight+独立评估入口：用训练真实小 batch 检查有效实际参数更新（G3/G4），预检保存隔离 checkpoint，测试入口严格读取相同冻结配置；若实际 validation 用于流程验收，只验证程序/输出完整性，不依据指标调整方案或选择超参。正式 30 epoch run 独立启动并以每个已完成真实权重进行完整 validation OPE。测试 preflight 用独立路径，不污染正式 epochs.csv、不得汇报为正式结果。
- 正式四门 G1–G4 + G5 必要 preflight 都 PASS 后可训练。真实 epoch 覆盖/完整评估 ledger 只能在实际完成后标 PASS。新增 audits/data_loading/{split_inventory.json,frame_mapping.csv,sensor_schema.json,decoder_parity.json,loader_contract.json,loader_io_profile.json,train_input_signature.json,eval_input_signature.json,sequence_trace.jsonl,errors.csv,eval_coverage.json}；与 G2/G3/G4 共享各自实际数据，不再造第二套虚假统计。four_gate_report.json（保留兼容旧文件名或明确新 schema 及兼容）加入 G5，建议另输出 data_loading_report.json 由同一实际检查结果派生。PASS/FAIL/NOT_RUN/BLOCKED 及原因；任何缺失不声称训练全部完成。

### 12.7 最终必须确认的实际接线与交付

修改后回读实际 train CLI → train_script → build_dataloaders → dataset/frame index → shared decode → collate → Actor → KPF4；eval CLI/watcher → datasets registry → SequenceList → streaming shared decode → OnlineTracker.initialize/track → evaluator/metrics。记录每处实际文件/函数/commit、真实 config key、loader statistics、state/label 访问边界、三域 sample/sequence/frame 数及 error 例子。禁止只有新增接口、旧入口仍绕过共享 decoder/新 sampler/新 collate。将正式运行指向新的输出目录且保留 v0.5.0/v0.4.7 历史记录。训练/评估均在 SSTtrack_newenv，依实际资源给 PID、GPU、日志首步、完整 checkpoint 数及实际评估队列状态。若缺真实数据/权重/GPU/env，报告具体阻塞，不能伪造运行结果。

## 13. v0.5.2 最高优先级修订：DaSSP-Net 原生波段、同域联合批次与双表示空谱交互

本节是本轮正式实现规范，不是额外消融。纠正此前 32 通道 padding 误解；32 是 DaSSP-Net 的内部 batch size。凡上文历史引用、旧源码或配置仍出现 padded C=32/25、混合不同 domain 的 dense tensor batch、FC 可选可视化或 learned C→3 代理，均由本节替代。SCTM、CRDMD、损失、NFE4、因果协议、G1–G5、全量训练、逐 epoch 保存与独立 OPE 继续有效。正式输入改动会影响权重结构与输入分布，旧 KPF3/KPF4 权重不冒称可 strict resume；复用经过审核的兼容预训练 backbone，另起 v052 run，其他现有进程保留。此修订是独立设计，不声称 DaSSP-Net 原生实现了 Diffusion/Mamba、四阶段双向交互或全量无放回覆盖，也不宣称未经训练的性能提升。

### 13.1 固定 commit 的真实源码证据（先复核再修改）

引用均为 hscv/DaSSP-Net commit dd78e70e9abd1b3f340d442819927bef8a26c593。下列 blob 身份用于源码证据表，不用 README 代替调用链。

| 文件/真实证据 | 观察及采用边界 |
|---|---|
| [experiments/vipt/deep_all.yaml](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/experiments/vipt/deep_all.yaml), blob ab7d099ba18c760a82e20330d3e570137d907fe6 | TRAIN.BATCH_SIZE=1，注释内 batch32；search 1/256/factor4/center3/scale0.25，template 128/factor2/center0/scale0；SAMPLE_PER_EPOCH5600、VAL null。32与光谱通道无关。训练次数、jitter配置不是 KPF4 强制值。 |
| [base_functions.py](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/train/base_functions.py#L100-L184), blob 4527e0e35fb2e17693a3756daf9ca21054e60fac | 显式构造 VIS/NIR/RedNIR 三个 HSI3D Dataset，LTRLoader 外层 B=1，stack_dim1。参考数据集 registry 和统一训练入口。 |
| [sampler.py](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/train/data/sampler.py#L47-L181), blob e9584e6100244f2d7db129743f85355a8450dfb9 | p_datasets=[19205,8161,6389] 是源码硬编码采样权重，不是本服务器实际数据量；先随机选择域，再循环 batch_size_num=32 同域采样，random.choices 有放回，逐样本 processing 后 unsqueeze/cat。仅借鉴域内组批，不复制固定权重/有放回或嵌套 batch。 |
| [loader.py](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/train/data/loader.py#L74-L121), blob c70ac5d6484a368ed6564486f39b1db86a97a34f；[actors/vipt.py](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/train/actors/vipt.py#L48-L65), blob be53c4da15f0e9e5bde7154234b1eb6fb6522ef4 | 每 sampler item [T,32,C,H,W]，outer stack 为 [T,1,32,C,H,W]，actor 在单 template/search 配置下展平 outer×inner 得 [32,C,H,W]。保留本项目 batch-first 三搜索帧接口，不复制单 search actor。 |
| [hsi3d.py](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/train/dataset/hsi3d.py#L118-L180), blob 417f69bfe69f0c3baa969b78bc91a335f9f220de | X2Cube 4×4 或5×5、RedNIR 截最后一带，分别得到15/16/25；逐带 minmax→uint8；配对 FC JPG 在前三通道，拼接后18/19/28；不存在跨域光谱 padding。KPF4 保留原始位深、float32 冻结归一化、两路分别输入。 |
| [processing.py](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/train/data/processing.py#L71-L129), blob 2d99ff00583bebf38c35c30a69f97269333e70e3；[processing_utils.py](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/train/data/processing_utils.py#L14-L81), blob 4d5d629fd888881b8abbd0a7e60ebcaabbe2b387 | sqrt(area) crop、中心/尺度扰动、ceil/round、copyMakeBorder 的空间零填充、resize 和 spatial mask；不是光谱填充。KPF4 沿用已验证 G1 crop codec 禁混用坐标定义，共享 HSI/FC 几何。 |
| [transforms.py](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/train/data/transforms.py#L219-L313), blob 28700f63dc1f8568c2af609d5610b9e0f3bc7b4a；[test/tracker/data_utils.py](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/test/tracker/data_utils.py#L26-L47), blob ac3324f5849eae49e6dc490cf22620510bc90bac | float tensor/255、FC ImageNet mean/std、按 C 重复/截断 stats；ToGrayscale 读取版本存在提前 return。不要复制 RGB stats 到物理 HSI 或对原生波段做灰度变换。 |
| [tracking/test_hsi_mgpus_all.py](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/tracking/test_hsi_mgpus_all.py#L18-L121), blob d8e6566a6e5eb640d6ad0718be8eb56dc3b53b8d；[test/tracker/vipt.py](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/test/tracker/vipt.py#L42-L89) | 测试同样按域拆 Mosaic 与逐带 minmax、读取 FC，再拼接；首帧 GT 初始化、后续预测中心裁剪。源码中训练 cv2 JPG 未显式 BGR→RGB，而此测试脚本显式转换；不可照搬，需本工程统一明确 RGB。两套 FC/raw 列表分别排序并非严格身份配对；本工程必须做帧身份验证。 |
| [vit_ce_prompt_all.py](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/models/vipt/vit_ce_prompt_all.py#L25-L105), [输入与 prompt](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/models/vipt/vit_ce_prompt_all.py#L218-L271), blob 5e0cf94e5604a29f0d68ddcda36eccccbf59c756 | 前3通道 FC，剩余 native；C识别域；FC Q/K、HSI V 的融合，低维投影，逐层 prompt 加入 ViT；第一层聚合光谱信息，深层接收上一层融合 prompt。不能称每层重新编码全部波段，不能称双向交互已原样实现。 |
| [patch_embed.py](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/models/layers/patch_embed.py#L34-L62), blob 33428dab50d88054b68c35ca1db83ac7fa1ea05b；[QRN3D.py](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/models/vipt/QRN3D.py), blob af2a458b7db2a73f68c45052870521013176244e | PatchEmbed_HSI Conv3d(1,768,k=(3,16,16),stride=(1,16,16))，无 spectral padding，输出 C-2 个重叠光谱窗口（13/14/23）及固定空间 N、D768；QRNN 沿光谱窗口传播，不是视频跨帧 Mamba。KPF4 保留 native 轻量 stem 与四软组，不另加重型 QRNN/3D 编码器。 |
| [domain_adapter.py](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/models/vipt/domain_adapter.py#L11-L55), blob 6e9cdc0a6bb6b08baba609a77f35620bc2591d2b | 三域各自残差 bottleneck adapter，norm_mode选择，非硬专家学习路由；README 有共享预训练/域适配两阶段描述。KPF4 默认共享 sensor-conditioned adapter、一套参数联合训练，不另做分域微调或额外专家。 |

### 13.2 原生波段数据与官方伪彩配对

1. 枚举实际服务器 HOT2023 training/validation/三域目录；确认官方 raw/FC 配对路径及 dataset schema。唯一 pair key=(split,domain,sequence,target instance,frame_id)，按官方帧编号和实际 annotation mapping 对账，不依赖同样长度、独立 sort、模糊 basename 或替换路径。FC 与 raw 是同一物理 observation 的两种表示，不重复算样本。每条 FrameRecord 加 raw/FC path、各自 hash/dtype/shape、domain/native C、known layout、FC provenance、registration；缺配、-ID冲突、图坏、跨 split、坐标未证实均列出。确认官方 FC 不含标注绘制、未来帧或跨测试序列统计造成的泄漏；未能确认时不声称已无泄漏。缺失 FC 不允许悄悄删样本或默认生成 RGB，报告并阻塞，由用户明确决定另一套经过验证的单帧构造协议。
2. native raw mosaic 用原始位深读取，按真实 sensor tile/schema 拆 cube：15 RedNIR、16 VIS、25 NIR（真实定义核对），全带保持原生 C，不对齐到32/25，不复制波段，不填补无效物理 bands。native fixed scale/training-only stats 保持 float32；band_mask 表示真实 band validity，不表示人为通道填充；meta 真实波长或 unknown+ordinal。任何模型算子按动态 C 运算；禁止 Conv2d(in_channels=32/25) 直接作用于 raw C，若旧 stem 是固定 C，改为共享逐带编码/现有 mask-aware stem 后聚合成 D128；核实真实 shape，不虚构原实现。固定32/64/128是内部特征维数时保留。SensorAdapter 若原式 count/mask.shape[-1] 用作跨域识别，重审语义：用 declared native C、有效带比例 valid_count/C（仅带质量含义）、native_count/25（如确需统一量纲）、真实 sensor meta 或 existing domain embedding；25 只常量标度或 native 最大校验值，不是输入通道。不得靠旧 padding 比例推断 domain。
3. 官方 FalseColor 单独 cv2.IMREAD_COLOR 读取并 BGR→RGB；train/test 同一 reader，同一 channel order 和 weight 对应 normalization（通常 ImageNet，仅按实际 pretrained checkpoint 核验）。HSI 禁 RGB ColorJitter/灰度、JPEG、颜色通道置换、minmax→uint8；FC 可用轻量真实已配置 photometric transform，空间 flip/geometric transform 必须共享，严禁独立随机裁剪。若 FC 和 HSI cube 尺寸不同，真实 registration/projective transform 需先证实；经证实映射至统一 cube/grid 坐标，不能仅凭 resize 认定配准。原图/mosaic/cube/FC/搜索/响应坐标 mapping 各有明确单位、原点与变换；同一 GT 一次正确转换。
4. 唯一 shared reader 返回 native[C,H,W], fc_rgb[3,H,W], band_mask[C], band_meta[C,...], image-only source/registration metadata。禁止 GT 参与 decode/normalization。处理时一次 CropSpec、同一空间采样位置、同一越界 support/padding mask、同一 flip，分别插值 HSI/FC；空域 padding 算子不能碰 spectral axis。norm 与 pad 顺序明确：若在 normalization 后采样，则 normalized 空间填充值0；若先 pad raw 再 normalize 需显式把 pad positions 置为约定值，不能让 train/test 产生不同 border artifact。模板只读/裁一次；T<=3 短 clip temporal pad 为有限0/false（独立于 spectral validity）；每个真实 search 的两个表示必须一并进入 active model step。

### 13.3 全量同域 BatchSampler（禁止复刻有放回的 32 内部采样）

原始三域分别建立 dataset index 与 eligible terminal anchors E_d。采样计划与训练数据读取可解耦，但 ledger 必须审计 optimizer 实际消费而非计划。每个 epoch：使用确定性 seed 洗牌各域 E_d；切成物理 batch size=4 的同域 batches（尾批全部保留）；打乱所有同域 batch 的顺序，交给共用 Dataset/Loader/Actor/model/optimizer。保持 epoch 内每个 eligible terminal anchor 恰好一次；历史 search 和模板可在其他 clips 重复作为条件视觉帧，另统计其实际曝光；不能误称物理帧只出现一次。已有合法短 clip 和 template-only/invalid/absent 分类严格延续 §11。训练中随机抽取有限跨度、严格有序的历史视觉帧；不因 clip 短或少于 batch4 丢失 terminal anchor。

伪码（实现必须适配真实 sampler API 并有单测，不新增无调用空壳）：

```python
batches = []
for domain, ids in eligible_anchor_ids_by_domain.items():
    shuffled = deterministic_shuffle(ids, epoch, domain)
    for start in range(0, len(shuffled), microbatch_size):
        batches.append(shuffled[start:start + microbatch_size])
batches = deterministic_shuffle_batches(batches, epoch)
yield from batches
```

微批物理 B 默认4（根据真实 GPU 调整）、accum4 nominal effective B16，仍一套梯度更新，可在累积窗口内含多个域，但任何 dense batch 内 C/domain/schema 一致。最后一个累积窗口和各域尾批按实际 supervision denominators 归一化，保留 §11 G4 损失加权定义和梯度等价验证，不简单把不同大小 batch 均值除4。不能用 fixed random sample budget、replacement、drop_last、复制尾样本、过采样域或 workers retry 隐藏失败。实际每轮 clip 数=sum |E_d|，microbatch 数=sum ceil(|E_d|/B)，按实际 batch 多少算 optimizer steps，scheduler/warmup 绑定实际 optimizer step；日志记录 domain、native C、batch clips、有效 search/targets、loss sum/denom 与 grad accumulation 窗口。多 GPU 仅在真实启用时实现全局 unique ledger、避免 DistributedSampler 补样重复、验证变长尾批同步；没有验证就保持单 GPU 正式训练。

Batch-first typed schema：template_hsi[B,C,128,128]、search_hsi[B,T,C,256,256]；template_fc[B,3,128,128]、search_fc[B,T,3,256,256]；native masks[B,C]/[B,T,C]、native meta[B,C,M]/[B,T,C,M]；temporal_valid[B,T]，T=3 collate 仅时间右 padding；domain id/schema 一致。FC/HSI 同一 batch 保证各位置帧 ID/crop 一致。Model 不接收 audit ID/GT，actor labels/geometry 分离。不要将不同域样本 stack、padding/重复波段来迁就旧 loader。测试仅当前帧 B=1/C native，无 domain batching / gradient accumulation。

### 13.4 DSSAB 中原生 HSI—伪彩空间先验的深层交互（KPF4 独立适配）

a) 原生 HSI 路：动态 C 的现有轻量层次共享 stem，保留所有有效带、全带 residual、G4 soft spectral groups；输出与 patch16 空间网格对应的 S_z/S_x，D128。模板固定建立组槽，搜索各自真实 band mask 重新归一；不将15/16/25硬切为相同 G×3，更不将 group count 当波段数。四软组为 KPF4 自身保留机制，不是 DaSSP 的 C-2 滑窗。

b) 伪彩 ViT 路：真实配对 FC_z/FC_x → 经验证预训练 ViT-B/16 patch embedding，P_z/P_x (B,N,768), Nz=64,Nx=256。按真实 pos/CLS 与 z/x join 约定；禁 CE 保持 dense grid。取消 learned C→3 空间代理，不增加第三个视觉分支；初始化权重来源、训练数据独立性、shape matching、加载比例继续按 §2。

c) 复用四阶段 DSSAB adapter（每阶段3个 ViT blocks），参考原 DaSSP 的 FC Q/K、HSI V 交互，但四阶段对称回流属于 KPF4 独立设计。对模板与当前搜索分别构造当前空间 token P_m、同网格 native S_m（包含已有 full-band/soft-group fusion）。令 A_m=softmax(Q(P_m)K(P_m)^T/sqrt(d))，V_m=V(S_m)，P'_m=P_m+Proj(A_m V_m)，低维 QK 初始建议 d=8（基于源 FusionModule 的低维设计，不声称与源权重兼容）。使用现有 adapter 权重角色，避免额外重复全宽 attention/大 Transformer；空间 mask 仅在有真实有效区域时正确屏蔽且处理全 masked 行，不能假装在空间外有有效 token。联合 z/x ViT blocks 后将更新的 P_m 投影回 native D128，进行已有组内/组间和 full-band 融合。四阶段共享或独立参数遵循现有实际配置，明确 trainable/frozen；不无依据新建3个大 backbone 或新门控。共享 sensor-conditioned adapter 在同一模型中接收实际 domain/native meta，避免硬专家路由及为每个域各训一个跟踪器。固定 D128 最终视觉表征进入 SCTM/CRDMD，跨帧 state 不携带 GT/历史框；仅真实 observation 推进一次，与 NFE4 去噪迭代解耦。

d) 必须先阅读服务器实际 DSSAB 的 Q/K/V 投影、stem、sensor adapter、freeze、optimizer 参数组以及 token grids，再改最小必要路径；若已实现等价数据流，保留并提供证据。新 fusion 运算和已有 attention 并存时核实复杂度和重复计算。复用预训练 ViT 遵循历史 §2；FC/HSI 新鲜损失监督不再单独调权，不做额外消融和验证集调参。所有新增参数被实际训练、FC 和 HSI 两路输入均对输出有数据依赖；不能只打印网络图或返回未消费 feature。QRNN 光谱递归不称视频 temporal Mamba，KPF4 不另引入 QRNN。

### 13.5 训练与测试的一致性、日志和验收

正式 YAML 在 experiments 实际 schema 中增加/替换明确的 semantics（示例名而非强制复制不存在 API）：DATA.NATIVE_BANDS={RedNIR:15,VIS:16,NIR:25}，DATA.SPECTRAL_PADDING=false（若不需要该键直接删旧 max_bands padding），DATA.FC.PAIRED=true、DATA.FC.COLOR_ORDER=RGB、DATA.BATCH_SAMPLER=domain_homogeneous_full_coverage、TRAIN.MICROBATCH=4、ACCUM_STEPS=4，TRAIN.SPLIT=training、TEST.SPLIT=validation；resolver 检查用户已有键、实际引用和冲突，不允许无效配置。三域取值仅在实际 sensor schema 验证后锁定。checkpoint 保存完整 dataset pair manifest fingerprint、domain schema/decoder/registration/normalization、model+optimizer+step scaler/RNG 及 sampler epoch 状态。正式测试 reader 与训练共用，不依据测试数据计算 normalization；OPE 第一帧 GT，其余仅 current paired observation 和 preceding pred/state。测试不读历史/当前/未来 GT（metric evaluator 独立获取），不单独划 validation/test。依 §7 watcher 每轮原子 checkpoint ready 后完整独立评估。版本不兼容 fail 而非 strict=False 默默加载。记录真实训练速度、GPU mem、Params、FLOPs/MACs（不支持自定义 scan 的统计明确未计部分或独立实测）、模型/全流程 FPS、domain native C 与 NFE4；统计随 C 变化的计算，不把单域 FLOPs 冒充三域统一结果。

新增 G5 子项（须调用实际训练、测试入口；preflight 非消融）：
- G5.6 原生 C/配对身份：每域实际 decode/dataloader/model hooks 证明15/16/25原生通道，无人为25/32、无补波段；FC RGB color swatch、BGR负例、HSI原始位深对拍、same frame train/test reader parity；三域真实 raw/FC 全量 frame pair ledger、hash/registration/annotation mapping；同数量错-ID、目录跨 split、缺配和损坏均 fail。FC 只允许经源码/数据证据的当前帧官方表示。不得以合成 FC 代替真实数据预检。
- G5.7 domain batching & coverage：以小型不整除三域 fixture + 实际全量 dry sweep + 实际每轮 ledger 对拍；每域 anchors planned/loaded/forwarded/optimizer_consumed 唯一 ID 分别一致，尾批全保留，域内 C 同质、故意混域 fail，batch sampler 与 random shuffle/DistributedSampler 不冲突；实际 grad accumulation 跨域可运行及最后不整除分母正确，坏样本不能 replacement。记录域别样本数、batch 数、搜索帧数和 optimizer count。
- G5.8 shared geometry：构建同位置 marker/格点的 synthetic HSI+FC，四边越界、非正方原图、随机 shift/scale、flip、template/search 不同 size；检查两路 crop spatial support/对齐、原图归一化 local grid→map-back 及 G1 golden。三域实际配对可视化 overlay 仅在本地；不能假设 FC 和 mosaic 坐标一致。真实测试前后 reader/crop spec parity。
- G5.9 正式 GPU 三域前/反向：检查实际 FC patch embedding 输入3、native 输入C、各阶段 FC Q/K、HSI V、反向梯度、pretrained frozen 参数与 optimizer actual trainable map、D128 输出、SCTM 跨帧状态、base/final/diffusion loss support；用输入 perturbation/梯度依赖检查两路均被消费（correctness 单测，不是训练消融），masked invalid band/temporal pad 不改变有效结果；FC 不跨帧注入未来信息，G3 的 GT poisoning/causal tests 继续。若旧实际代码没有预期接口则按真实调用重构，不臆造路径或声称已训练。
- 审计输出 audits/data_loading 增 native_band_contract.json、paired_frame_manifest.csv、paired_registration_report.json、domain_batch_coverage.csv、dual_input_gradient.json、domain_io_profile.json，引用同一 inventory/G2 ledger 与 G5 report，不复制统计制造假 PASS。保留旧运行及权重，正式启动前实际核对完整新配置及 GPU progress；用户要求先检查无问题，再执行30轮，逐轮完整 validation；无真实数据、GPU、权重或保证配对则明确 BLOCKED，不虚构训练结果。禁止未经要求做多模型实验或消融。
