# Codex 完整执行提示词 v0.4.7｜Diffusion–Mamba–HST：单一强主模型 KPF3

## 0. 任务边界与最终目标

你是本独立高光谱目标跟踪工程的代码执行代理。以磁盘或仓库实际最新版为准，当前提供的可核查代码基线是 v0.4.1，原始路线为 KT3，增强基础为 KP3。本提示词取代 v0.4.6 等旧服务器任务中有关候选设计、矩阵实验、先训练旧模型再比较的安排。此次 **只实现并训练一个主模型 KPF3**：Native-Band Hierarchical Joint Transformer Backbone + group-level Causal Visual SSM + Multi-Condition Diffusion Mamba Decoder。保留已有旧模型、配置、接口、历史结果；不新增或启动消融、扩散对象对比、模型选择矩阵，也不用验证集做超参数搜索。代码工程单测、梯度/缓存等价、真实数据预检、复杂度实测是必要验收，不是科研消融。不宣称任何结构已经提升跟踪性能。

固定 HOT2023 的所有 training 用于训练、所有 validation 用于逐帧 OPE 测试；不另划验证集、不寻找额外 test。固定现有 Conda 环境 SSTtrack_newenv，缺少依赖时按实际兼容性补装。完成检查后直接启动真实训练及独立逐 epoch 评估进程，无须再次询问是否启动。不得用合成数据或仅输出实现计划替代正式训练。已有明确阻塞（环境冲突、数据歧义或 GPU 不足）才据实报告。不得清除已有仓库、权重、日志或其他用户进程。只修改授权工作目录；不得对外发送用户数据、私有源码、权重或科研内容。

## 1. 先学习源码、复核实际工程，不得臆造

先读取 docs/SOURCE_AUDIT_V04.md、docs/SOURCE_AUDIT_V041.md、README、实际模型和数据/训练/测试调用链；git status、实际 commit、当前未提交改动、可恢复方法记录到本地文档。若不在 Git 工作树，明确报告实际状态。通过固定 commit 的真实 .py 文件逐项复核下面的公开机制。使用 git show COMMIT:PATH、rg -n 或可读取的公开源码接口；记录许可证。独立实现适配机制，不复制外部整个 tracker，不称为原项目复现。本文描述的是有源码依据的适配选型，新增结构、维度、缓存和验收为本工程设计，不是外部项目原有结构。

| 项目（固定源码） | 实际机制与采用边界 |
| --- | --- |
| [CSSTrack HiViT PatchEmbed/PatchMerge L94–145](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/models/csstrack/hivit.py#L94-L145)、[L148–269](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/models/csstrack/hivit.py#L148-L269) | 3 通道输入、外层 patch16 内 4×4 子 patch、2×2 merge、非主 stage 无注意力；Base 512/20 主 stage。借鉴子 patch 层次，不复制通道与深度。 |
| [CSSTrack base_backbone L36–106](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/models/csstrack/base_backbone.py#L36-L106)、[csstrack.py L66–249](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/models/csstrack/csstrack.py#L66-L249) | z/x 分别插值位置编码、前部编码后拼接主 stage；配对光谱排序后 3×3 波段组及 SSTAttentionFusion。保留本项目原生 4 软组与全波段 residual，不复制硬选带或时序队列。 |
| [DaSSP-Net vit_ce_prompt_all L109–268](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/models/vipt/vit_ce_prompt_all.py#L109-L268)、[L289–397](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/models/vipt/vit_ce_prompt_all.py#L289-L397)、[attn_blocks L20–103](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/models/layers/attn_blocks.py#L20-L103) | ViT/HSI prompt 逐层注入、z/x 联合 token、CE 删除 token 后复原索引；借鉴深层 prompt 与联合注意力。规则密集扩散网格不采用 CE，不直接拼 RGB+HSI 或载入 ViT768 参数。 |
| [HyperTrack_online L53–147](https://github.com/supertyd/HyperTrack/blob/dfec0fbb02a0435a3620daf390a27c8a3739cbfc/lib/models/HyperTrack/HyperTrack_online.py#L53-L147) | 非对称混合注意力、独立 HSI 路径；模板 qkv 缓存的合法性取决于模板不依赖当前搜索。本设计使用双向联合注意力，只缓存独立 stem，不缓存交互后的模板跨帧。 |
| [HoTMoE vit_prompt L441–497](https://github.com/supertyd/hotmoe/blob/ed43b0dd03fd1643d5fd136d6c1f95aeb5b27d04/lib/models/hotmoe/vit_prompt.py#L441-L497) | 光谱特征聚合、top1 专家路由等；借鉴多层光谱提示，不在本轮增加 MoE、硬路由或四套大型 backbone。 |
| [ODTrack odtrack L41–60](https://github.com/GXNU-ZhongLab/ODTrack/blob/88c0a8e4b50faa8fe4e087f1f4b634dc78b6911d/lib/models/odtrack/odtrack.py#L41-L60) | track_query 跨 search 传播且该版本 detach。借鉴隐式帧间 token 传播，保留本项目 clip 内可微 BPTT，不复制 stop-grad。 |
| [DiffusionTrack diffusiontrack L177–219](https://github.com/VISION-SJTU/DiffusionTrack/blob/1910ff52ef1fd879961258a378563eba270bf983/lib/models/diffusiontrack/diffusiontrack.py#L177-L219)、[L364–422](https://github.com/VISION-SJTU/DiffusionTrack/blob/1910ff52ef1fd879961258a378563eba270bf983/lib/models/diffusiontrack/diffusiontrack.py#L364-L422) | encoder/decoder 分离、噪声 box、cosine 与 DDIM；发布此版是 box 实现，不能称论文完整版 point set。不能照搬其固定 batch/候选更新阈值或声称其变量赋值等于 self-conditioning 生效。 |
| [官方 Mamba mamba_simple L208–253](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/modules/mamba_simple.py#L208-L253) | causal conv cache、input-dependent delta/B/C、selective recurrent update；空间 native Mamba 与本项目可微 functional temporal step 是不同实现，不混用权重或称后者官方 fused kernel。 |
| [ZigMa model_zigma L95–130](https://github.com/CompVis/zigma/blob/37d837bfb787cbd2c349d8bc37596c2009443187/model_zigma.py#L95-L130)、[L388–460](https://github.com/CompVis/zigma/blob/37d837bfb787cbd2c349d8bc37596c2009443187/model_zigma.py#L388-L460)、[L688–794](https://github.com/CompVis/zigma/blob/37d837bfb787cbd2c349d8bc37596c2009443187/model_zigma.py#L688-L794) | 文本交叉注意、时间调制、扫描顺序/逆序恢复。转化为跟踪视觉 token 的条件注意力与规则空间扫描；不是图像生成网络复现。 |
| [DiM normalization L122–137](https://github.com/tyshiwo1/DiM-DiffusionMamba/blob/292b2285de2f979cf5ac84ab90cbee20cdf1f2f3/mamba_attn_diff/models/normalization.py#L122-L137) | time/conditioning 的 adaptive scale/shift。借鉴独立 timestep 与视觉 affine。 |
| [Diff-Mamba model L75–93](https://github.com/maluan-ml/Diff-Mamba/blob/f0da2e3dbb4bf4c4e2a924ac3514af18bb157259/models/archs/model.py#L75-L93) | Gated-Dconv FFN 属于图像恢复代码的局部空间特征模块；使用本工程已有 LocalGatedFFN，不把它的图像恢复目标移植到跟踪。 |
| [HyMamba 论文](https://arxiv.org/abs/2509.08265)、[DeTrack 论文](https://papers.nips.cc/paper_files/paper/2024/hash/a4c680b456b9750003c8a494a5b165dc-Abstract-Conference.html) | 未实际取得可审查的官方代码时仅作论文依据，不虚构代码函数、性能、结构或默认参数。 |

输出 docs/server_source_evidence.tsv：项目 URL、commit、blob SHA（可取得）、文件、函数/类、行范围、观察事实、适配设计、当前模块、具体代码 diff、测试命令、真实输出路径。verified_source / paper_only / unavailable / independent_design 区分；访问失败记录错误而不是假装已读。只有独立设计可明确标记本工程实现，不得冒充来源机制。保留现有证据表和旧功能，不伪造验证、指标或权重。

## 2. KPF3 唯一主模型：完整架构、张量及数据流

目标：单目标视觉跟踪，不进行 HSI 图像生成、轨迹扩散或新增 anchor/reference box。扩散对象延续 KP3 的五通道局部定位响应场，保持 dense grid。所有尺寸为计划配置；实际运行按有效 YAML 和真实 batch 计算，不硬编码。

默认模板 128×128、搜索 256×256、输入填充至 C=32，15/16/25 个原生物理波段分别有效；patch=16、D=128、G=4、heads=4。Z 的外层空间网格 8×8、N_z=64；X 的网格 16×16、N_x=256。训练 1 个过去模板和 3 个严格按先后排序的可不连续搜索帧；测试逐帧。B=clip batch 数。

```mermaid
flowchart TD
 Z["原生模板 HSI + band mask"] --> H["共享层次化 Native-Band Stem"]
 X["当前搜索 HSI + band mask"] --> H
 H --> G["PairSpectralGroups：全波段残差 + 4 软光谱组"]
 G --> J["4× Joint Transformer + progressive group prompt"]
 J --> ZM["联合模板 token Z：64×128"]
 J --> GM["搜索组图 Xg：4×256×128"]
 J --> XM["搜索匹配 token X：256×128"]
 GM --> T["Causal group visual SSM：每帧更新一次"]
 XM --> T
 G --> T
 P["上一帧外部 conv/ssm/token state"] --> T
 T --> F["密集视觉条件 F：256×128"]
 T --> S["当前 4 个时序 token"]
 T --> NS["下一帧外部状态"]
 GM --> GP["每组 2×2 空间池化：16 tokens"]
 ZM --> M["静态条件 memory：84 tokens"]
 GP --> M
 S --> M
 F --> D["4×多条件 Diffusion Mamba Block"]
 M --> D
 Q["噪声响应场 x_k：256×5 + timestep"] --> D
 D --> O["预测干净 5 通道响应场"]
 O --> I["DDIM 4 NFE；最终峰值 + 局部几何解码"]
 I --> B["当帧目标框"]
```

当前实际瓶颈：
- hsi.py 的 BandStem 为 stride16 单波段卷积 + stride8 辅助，非完整 HiViT；LocalCrossBlock 默认 2 层为双向 cross-attention，而非标准 concat 自注意力。
- group_interaction.py 逐层更新搜索 group/map，并将当前模板特征加入 group keys；temporal.py 的 Cache 有 conv、ssm、tokens，既有功能式状态更新。
- conditional.py 的 ConditionalLayer 以融合视觉 F、timestep affine 调制、局部 depthwise conv 和空间 Mixer 为主，无每层显式模板/组/时序 cross-attention。Tracker.context 当前只传 F 等上下文；密集分支的 self.pos 已定义但未用于其去噪输入。新分支须实际消费新位置投影，避免死参数。
- 旧代码全部保留。改造新类、新配置路径、接口适配兼容旧 checkpoints。不能用 strict=False 全局吞掉不匹配、不能将旧权重当作新模型已预训练。

### 2.1 Backbone A｜共享原生空谱层次化 stem（HiViT-style）

拟新增 lib/models/dmhst/backbones/hierarchical.py 的 NativeHierarchicalBandStem，沿用 BandStem(z,band_mask,wave)->(B,C,N,D),H,W 合同。每个波段共享权重，模板与搜索共享参数：
1. 无效波段在进入算子前 masked_fill 为 0（包含无效 sentinel NaN），按 B×C 独立输入共享 Conv2d(1,32,kernel4,stride4)；不将 C 当 RGB，不混合填充 band 与真实物理 band。
2. Stage0：外 patch 内 4×4 个 inner tokens，D0=32；2 个 pre-norm residual MLP（ratio2），不在每个 band 全图堆 expensive attention。
3. 相邻 2×2 subpatch 拼接 → LN → Linear(4D0,64)，形成外 patch 内 2×2 tokens；Stage1 同样 2 个 MLP。
4. 再做相邻 2×2 merge → LN → Linear(4×64,128)，外 patch 网格仍 8×8 / 16×16。通过 reshape/permute 验证空间顺序，无错列，无额外下采样；使用真实 H,W 计算。
5. 加入原有 wavelength/known metadata embedding 并做 LayerNorm，最终 mask 无效 band 输出，确保额外真实有效 band 对表征有可微贡献。不要把真实波长未知的占位值当成 nm。
6. 高分辨率 per-band tensor 开销可能较高，实测 peak memory 与 AMP；如确需优化，只做按 band chunk/activation checkpoint 这种数学等价的实现优化，检查梯度和数值，不裁掉波段或改结构。训练禁止 cache detach；eval 只缓存模板独立 stem（含合法固定 mask/wave、设备/dtype/模板身份），新序列清空。

此为独立的轻量原生 HiViT-style stem，不是实际 HiViT-Base 或 DaSSP-Net ViT 权重兼容模型。此次主模型从头训练；rgb_prior=false，避免不明 HOT2023 泄漏和 3ch/512/768 映射问题。不叠加虚拟伪彩大网络，不下载盲目套用任务权重。既有 SpatialPrior 保留但不调用。

### 2.2 Backbone B｜4 层空谱 Prompt 联合 Transformer（ViT-style）

保留 PairSpectralGroups、SensorAdapter、GroupPromptInteraction 的现有核心机制，groups=4：
- PairSpectralGroups 根据模板和当前搜索带级描述符、真实 band mask/wave 输出 z_native,x_native、group prompt、zg,xg、weights、center、既有辅助损失；全带 residual 与组特征都保留。该分组依赖当前搜索，不宣称静态物理分区或固定跨帧 band assignment；学习槽编号一致，实际空间匹配/槽语义由可微模板描述和训练建立，记录 group_mass/entropy/weights 并检查有限。
- 初始 Z,X = LN(native + weighted group prompt + 分支独立二维位置/类型编码)，继续现有 SensorAdapter。标准联合 Transformer 4 层，D128/4 heads/MLP ratio2，PreNorm → 多头自注意力([Z;X]) → residual → PreNorm → FFN → residual；无 CLS 无 CE 无 token pruning。每层前在 attention normalization 中用独立 learned projection(zp/xp) 作为深层 group prompt；残差基底是当前 token，不能将输入 prompt重复无意识相加。联合后按实际 Nz,Nx 严格拆分。
- 沿用每层 GroupPromptInteraction(zg,xg,Z,X,weights,hz,wz)，用更新后的联合 Z、X 和组图 xg，返回新的 xg、X、xp；zp 保留本帧 template group prompt（模板 Z 已共同编码）。下一层用前一层更新的 xp。最后输出归一化的 Z,X、xg 和真正的模板组锚定描述 (zg*center).sum(2)。不强行增加模板 group 的状态写入或让它变长期 memory。
- 组级 prompt 和联合编码均有效驱动最后输出，检查梯度和参数更新。共享 group 模块的含义是组之间共享同层权重，不混同各层是否共享。
- 当前帧互相注意之后的 Z 与 X/组权重有依赖，不能放进跨帧模板 cache；每帧重算。只缓存未发生 pair interaction 的独立模板 stem。
- 数据 processing 生成空间 padding mask 并审计几何；本轮保持 KP3 已有 dense crop padding/响应监督语义，**不新增基于空间 padding 的 token 删除、训练监督屏蔽或推理峰值过滤**。真实谱带 mask 是模型必用掩码，空间 mask 先作真实 crop 审计，不宣称模型消费；如原实现确已用于某处，保留并测试其合同。不要混淆结构性谱带 mask、可见性和置信度。外层完整网格保持每个位置可表示。
- 位置由实际 z/x 网格归一化坐标及可学习 template/search type embedding 获得，避免错把 template index 当 search index。当前未验证的相对位置编码、RoPE、深层 CE、额外 MoE 均不加入。

### 2.3 组级时序 Mamba｜保留可微因果时序传播

真实 lib/models/dmhst/layers/temporal.py::StreamingVisualSSM 与 SelectiveStep 保留。输入 X、Xg、模板 group anchor、历史 Cache：
- X 读取 prior tokens（首帧结构性 valid=false），group-aware 以每组 map+匹配 X 汇聚 observation；q 用模板 group anchor 调节。
- 每个组独立递推 causal conv、输入依赖 delta/B/C，稳定负 A，conv width=3, state dim=8, expand=1；SSM 内积/指数与状态 FP32。输出新的 Cache(conv,ssm,tokens) 及读取当前 tokens 后的 F。K=G=4，tokens B,4,D；实际 Cache 张量 shape 根据代码核查，不能只存 tokens 丢掉 conv/ssm。
- 训练 clip 内 state 不 detach，严格通过 3 个有序搜索步 BPTT；不能加入未来帧/GT 框/轨迹作为条件；测试逐帧使用前一次 state 并在序列开始重置。首帧初始化行为保持真实 tracker 接口。实际不可见但输入合法的帧照常视觉传播；若数据短 clip 采用 temporal padding，pad 绝不可更新该样本 state/loss。
- 每次 Tracker.context 调用只推进一次视频 state，4 次 DDIM denoise 均只读新状态的 token。不要把空间 Mamba 的 scan buffer 当视频 cache；空间双向扫描不是视频时间双向。
- 当前版 pair group 是动态软分配；不伪称跨帧波段恒等对应。记录统计与真实序列状态稳定性，遇设计错误先最小复现。禁止用手写 confidence gate、可靠性阈值或历史框修补。

### 2.4 Decoder｜Multi-Condition Diffusion Mamba Decoder（唯一正式新版）

新增 lib/models/dmhst/decoders/multi_condition.py，保持原 ConditionalLayer 及旧 decoder 行为。新 conditioner 返回显式结构化 feature bundle，至少包含 F(B,Nx,D)、Z(B,Nz,D)、Xg(B,G,Nx,D)、current temporal tokens(B,G,D)、h/w、next_state、aux、stats。不要把 memory 临时藏在模块全局变量中、不要改坏旧六元组接口；Tracker.context 明确区分新版并适配 actor/cache。

构造单帧固定条件：
- F：完整 search 空间网格密集视觉条件，与 x_k 每个位置一一对齐。
- Z：4 层联合编码之后的模板 token，加 type/位置标识。
- P：每个最终 Xg 组 map 独立 reshape B×G,D,Hx,Wx → adaptive_avg_pool2d(2,2) → B,16,D；加入真实 group slot ID、池化网格坐标与 type embedding。保留全分辨率谱组信息已经通过 F/Xg/时序路径进入网络，压缩只用于 cross-attention memory。
- H：next_state.tokens，B,4,D，加 group slot/type embedding；不把高维 conv/ssm 原样拼成 token。
- Memory = concat(Z,P,H) 为 B,84,D，模板 64、搜索 group 16、时间 4。动态尺寸时用 real Nz + G×pool_h×pool_w + G。所有 memory token 有效来自真实输入；谱带填充已在 stem/group 排除；首个有效搜索有 current temporal tokens，不是假历史 token。不要另设全搜索 KV 再增加大量重复注意力。本轮以 dense F + 紧凑 M 为条件。

输入与输出：x_k ∈ R^(B×Nx×5)。H0=Linear(5,D)(x_k)+独立 normalized (x,y) position embedding；时间 k 经当前 emb_t sinusoidal+MLP。避免旧 add visual 再加同一 visual 的无意重复；选用新分支，F 通过下列每层 adaptive norm 显式注入。四个串联 block，均使用相同的该帧 M、F，而各层参数独立。每个 block 顺序如下：

1. Visual affine: (a,b)=Linear(LN(F))，shape B,Nx,D，timestep affine 用独立 Linear(SiLU(t)) 得到 6×D，分为 (sc,bc),(sm,bm),(sf,bf)，广播至空间位置。
2. Conditional Cross-Attention:
   Uc = LN(H)*(1+a+sc)+b+bc；
   Hc = H + CrossAttention(Q=Uc,K=LN(M),V=LN(M))，4 heads，输出 D。K/V 各自真实可训练线性投影，Q 来自已带噪、时间和密集视觉条件的序列。Cross-attn 每一个 block 都运行，而不仅在输入阶段融合。所有条件都可反传。
3. Conditional Spatial Bi-Mamba:
   Um = LN(Hc)*(1+a+sm)+b+bm；
   Hm = Hc + inverse_permute(Mixer(permute(Um)))。
   使用已有 Mixer 的真实 native Mamba forward/reverse 独立参数取平均，d_state=16,d_conv=4,expand=2；4 层交替 row snake / column snake / row / column，双向空间扫描后恢复原 grid；每次 denoise、每层/扫描独立重置，不缓存视频状态，不跨 batch 泄漏。
4. Local Spatial FFN:
   Uf = LN(Hm)*(1+sf)+bf；
   Hout = Hm + LocalGatedFFN(Uf,(Hx,Wx))。
   使用现有 LocalGatedFFN 的线性扩展、3×3 depthwise conv、GELU 分支与另一分支逐元素积、Linear 投影。它是标准特征级激活，不是目标置信门；不再叠加旧 ConditionalLayer 的另一套 local conv，避免重复。各残差可采用合理的稳定初始化，检查非零梯度、不可全部置零使关键参数失活。
5. 经过 4 层后 LN → Linear(D,5) → tanh 得到 x0_hat。保持旧局部几何编码/解码合同，不新增额外 box head、anchor、候选筛选阈值、运动规则或生成图像支路。

固定条件缓存：一次 context 构造 F、M、每层 (a,b) 和 K_i,V_i 投影。可用显式 q/k/v+ torch.nn.functional.scaled_dot_product_attention 实现；核实实际 Torch API 与 mask 语义，若不可用用数学等价的真实 attention。若用普通 MultiheadAttention 而没有缓存 projected K/V，不得宣称 KV 已缓存。缓存每个 frame 生命周期内有效，训练保留计算图、不 detach；每步重新投影 Q、重新计算时间 affine 和 spatial Mamba。接口 cache on/off 测试仅为功能等价性验收，不进行消融训练或性能排名。在相同 state/generator、相同权重及 dtype 下对拍 x0/box，缓存时不依赖 timestep；严禁缓存跨搜索帧的 F、M、KV、temporal updated state，或以 checkpoint 的状态替代现场 state 更新。

### 2.5 扩散训练/推理、损失与复杂度

保留 KP3 已实现 local response，object=response, mode=diffusion, prediction=x0, framework=ddim, response_style=local, localization=offset。每个网格位置 5 通道：2*heat−1、局部归一化 dx,dy、2*w−1、2*h−1；目标 support 内学习可表示的局部几何，背景几何保持 0。严格核对 DMHSTActor.response_target 与 local_support 对真实越界裁剪的语义。当前代码中 heatmap 最近点 scatter 即使目标在 crop 外也可能构造伪正样本；检查 target_in_crop 与 local support 以及可见性、标注坐标，确保不可表示目标不会生成错误定位监督，必要时修复并记录实际训练标签变化。不将当前 GT 输入 conditioner；GT 只用于监督、训练 jitter crop。不可用位置记录真实原因，不编造 mask 标签。

保留 Diffusion cosine T=1000、每样本随机 k，75% uniform/25% 实际 4 NFE DDIM 网格采样；x_k = sqrt(alpha_bar_k)*x0 + sqrt(1−alpha_bar_k)*eps。监督现有 x0 weighted MSE（heat 前景/背景、support geometry、background geometry 0.1）+ heat focal + 5 L1 + 2 GIoU + 已有 group auxiliary（权重以实际 config/actor 为准）；保留原 scalar weights。不要加入新的谱重建、轨迹、置信度、额外损失以追求打榜。self_condition=false，不做无依据前次预测辅助或额外 denoise prepass。训练每帧随机一次噪声/一次去噪 forward，不误称训练进行 4 次反向采样。

测试：每帧 context 一次；x_T 标准高斯 generator，DDIM eta=0 固定 4 NFE，复用静态视觉条件，依真实 Diffusion.times/sample 的数学与索引；DDIM 条件于初始噪声确定，不能声称任何随机种子完全一致。最终 x0_hat 最大响应所在位置解码局部中心/宽高，并映射回原图坐标。首帧 GT 只初始化，测试后续帧裁剪以先前预测中心和真实旧规则，禁止任何未来 GT 或失败真值重置。

复杂度只统计主模型一次（不做候选模型对照、不扫 NFE 参数）：total/trainable parameters、checkpoint size、显存峰值、首帧/常规帧 backbone+temporal、condition KV、每次及 4 次 denoise、端到端 FPS/latency、GPU 型号/精度/批数与 warmup/synchronize。理论：联合注意力 O((Nz+Nx)^2D) 投影另计；每 denoise block 交互 O(Nx·Nm·D) 投影另计；固定参数下 Mamba scan 随 Nx 线性，但不是整个网络线性；per-band stem 计算随波段数与实际裁剪尺寸增长。推理整体约 T_context + 4*T_denoise + T_crop/readout。profile 工具不支持 CUDA selective scan 时明确估算/未覆盖项，不把未注册 OP 算成 0 或完整 FLOPs，不编造速度。

## 3. 工程结构与唯一正式配置

参考 CSSTrack/DaSSP-Net/HyperTrack 工程组织；不照搬其接口负担：
```
lib/
  config/                     # parse/validate/freeze resolved YAML
  data/                       # HSI reader, manifest, protocol, geometry utilities
  models/dmhst/
    backbones/
      hsi.py                   # existing BandStem, soft groups, legacy enhanced
      hierarchical.py          # new native HiViT-style stem
      joint_transformer.py     # new 4-layer conditioner & feature bundle
      group_interaction.py
      spatial_prior.py         # unchanged legacy
    layers/
      mixer.py
      temporal.py
    decoders/
      conditional.py
      multi_condition.py       # new per-layer cross attention/SSM/local FFN
      diffusion.py
    heads/                    # existing readout/codec; no extra box candidates
    tracker.py
  train/
    actors/dmhst.py
    dataset/                  # dataset adapters, verified HOT2023 read
    data/
      dataset.py              # forwarding/compat as appropriate
      processing.py           # new real train processor
      processing_utils.py
      sampler.py
      transforms.py
      augmentation.py
    admin/                    # env settings, runtime, logs; no invented paths
    base_functions.py          # actual assembled config/dataset/loader
    train_script.py            # actual build model/actor/trainer
    trainers/
      base_trainer.py         # save/restore/epoch infrastructure
      trainer.py              # actual training loop
  test/
    tracker/dmhst.py
    evaluation/
    analysis/
experiments/
  dmhst/hot2023/kpf3.yaml     # sole new official experiment
  data/hot_training_validation.example.yaml
  debug/kpf3_smoke.yaml       # only debug/integration tests
configs/                      # keep old historical configuration files
tracking/train.py             # keep callable CLI
tracking/test.py
tracking/profile.py
scripts/train_and_watch.py
scripts/watch_epochs.py
scripts/preflight.py
tests/
docs/
```
Names are proposed actual additions, not existing files. Inspect each existing module prior to moving, keep wrappers for old imports and checkpoint schemas. Model/Actor/processing/trainers separate. The new training entry must actually route through train_script/base_functions and processor/sampler, not simply create empty wrappers. No independent val train loader, no validation-driven scheduler. Only new KPF3 official recipe and debug, keep historical configurations but don't schedule them.

config.load currently prefix-routes KP via configs/kt3_plus.yaml and merges legacy variant after user config. Implement explicit KPF3 registration and a resolved complete leaf YAML, strict schema, reject unknown keys and precedence conflicts. Resolve base A3/KP3 effective settings first, KPF3 recipe applies afterwards; CLI explicit documented overrides last; variant must match recipe; derive one authoritative recipe, no duplicated contradictory settings. Keep old key and legacy load behavior compatible. Do not copy YAML below alone as full recipe: resolve all required legacy fields, build actual full config. Proposed new key names must be implemented and validated, not silently ignored.

```yaml
# KPF3 canonical effective values (excerpt, not a drop-in config yet)
model:
  encoder: enhanced
  backbone_kind: hierarchical_joint
  stem_dims: [32, 64, 128]
  stem_depths: [2, 2]
  dim: 128
  heads: 4
  patch: 16
  ff_mult: 2
  cross_depth: 4
  group_fusion: true
  group_prompts: true
  spectral_groups: 4
  sensor_adapter: true
  visual_tokens: 4
  temporal_kind: ssm
  temporal_group: true
  temporal_current_read: true
  temporal_expand: 1
  temporal_d_state: 8
  temporal_d_conv: 3
  experts: 0
  rgb_prior: false
  enhanced_spectral_ssm: false
  use_history: false
  decoder_style: multi_condition
  condition_mode: layer_modulated  # implement explicitly; not old add
  decoder_memory_pool: [2, 2]
  decoder_ffn: local_gated
  decoder_local: false
  layers: 4
  mixer: mamba
  spatial_mixer: true
  ssm_backend: native
  bidirectional: true
  d_state: 16
  d_conv: 4
  expand: 2
  scan_order: axial
  template_cache: true
  decoder_condition_cache: true
  object: response
  mode: diffusion
  framework: ddim
  prediction: x0
  diff_steps: 1000
  diffusion_grid_prob: 0.25
  diffusion_train_nfe: 4
  response_style: local
  localization: offset
  self_condition: false
data:
  max_bands: 32
  template_size: 128
  search_size: 256
  clip_len: 3
  clip_span: 12
  contiguous_prob: 0.5
  search_crop_mode: gt_jitter       # implement and verify, not ignored
  template_factor: 2.0
  search_factor: 4.0
  center_jitter: 0.2
  scale_jitter: 0.1
  band_dropout: 0.1
  spectral_gain: 0.1
  flip_prob: 0.5
train:
  train_split: train
  sampling: uniform
  batch_size: 4
  grad_accum: 4
  epochs: 30
  lr: 0.0003
  weight_decay: 0.0001
  workers: 4
  grad_clip: 1.0
  amp: false
  save_every: 1
eval:
  split: validation
  nfe: 4
  include_init: false
```
Default physical batch4, effective batch16 clips (not physical16), last incomplete accumulation window correctly normalized. If user explicitly specifies physical batch16 then measure memory, set grad_accum appropriately; if native memory insufficient, use mathematically equivalent gradient accumulation / activation checkpointing or verified AMP as resource fix, record exact effective config; do not change model channels/depth/NFE or silently lower batch. AMP if enabled, FP32 SSM and diffusion numerical stability verified. All new and reused main model components train jointly from scratch: stem, groups/adapter, joint Transformer/prompt, temporal SSM, decoder including all QKV/FiLM/Mamba/FFN/output. No frozen random branch or unused parameters. Keep excluded historical modules out of KPF3 parameter registration. Optimizer trainable parameters complete and nonduplicated; preserve existing optimizer/schedule/weights unless actual incompatibility warrants explicit minimal fix. Save resolved YAML, code commit/diff, env, manifest SHA, actual seed, parameter names, optimizer groups. No tuning via validation.

## 4. 数据、lib/train 及 HOT2023 协议（必须完整实施）

在服务器实际核对下列源码，不将 CSSTrack-HOT2020 误称 HOT2023 文件；下列参考均为固定 commit。
- [CSSTrack processing.py L69–154](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/train/data/processing.py#L69-L154)、[processing_utils L12–143](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/train/data/processing_utils.py#L12-L143)：GT-jitter，按目标面积平方根/因子裁剪，联动框与 padding mask，变换、堆叠；沿用本项目 PyTorch crop 和 cxcywh 坐标验证。
- [CSSTrack sampler L42–177](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/train/data/sampler.py#L42-L177)、[base_functions L11–98](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/train/base_functions.py#L11-L98)：visible/causal/gap、processor 接口、loader 由 cfg 组装；不复制有放回固定样本数、首域限制、val loader、drop_last。
- [DaSSP-Net processing L71–137](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/train/data/processing.py#L71-L137)、[sampler L61–182](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/train/data/sampler.py#L61-L182)、[base_functions L31–181](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/train/base_functions.py#L31-L181)、[hsi3d L104–182](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/train/dataset/hsi3d.py#L104-L182)：HSI 三区域 loader、训练 crop 与马赛克重建；不得照抄伪彩拼接和硬编码路径。
- [HoTMoE hsi3d L100–161](https://github.com/supertyd/hotmoe/blob/ed43b0dd03fd1643d5fd136d6c1f95aeb5b27d04/lib/train/dataset/hsi3d.py#L100-L161)、[HyperTrack processing L158–281](https://github.com/supertyd/HyperTrack/blob/dfec0fbb02a0435a3620daf390a27c8a3739cbfc/lib/train/data/processing.py#L158-L281)、[sampler L61–175](https://github.com/supertyd/HyperTrack/blob/dfec0fbb02a0435a3620daf390a27c8a3739cbfc/lib/train/data/sampler.py#L61-L175)：真实多域通道处理、因果可见帧处理；以服务器实际存储规范为准，不能假定其他域切片泛化。
- [CSSTrack base_trainer](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/train/trainers/base_trainer.py)、[test_epoch](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/tracking/test_epoch.py)、[DaSSP-Net base_trainer](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/train/trainers/base_trainer.py)、[HyperTrack base_trainer](https://github.com/supertyd/HyperTrack/blob/dfec0fbb02a0435a3620daf390a27c8a3739cbfc/lib/train/trainers/base_trainer.py)、[HoTMoE base_trainer](https://github.com/supertyd/hotmoe/blob/ed43b0dd03fd1643d5fd136d6c1f95aeb5b27d04/lib/train/trainers/base_trainer.py)：临时 checkpoint 原子重命名与独立评估入口；实际保存频率分别不同，不称都原生自动 watcher。

### 4.1 数据全集、路径与泄漏审计
真实数据根通过既有服务器配置及授权目录查找；不递归扫描其他用户数据，不杜撰路径。审计所有 training 和 validation 目录及域，支持根目录先 split 再域或域/各 split，内部 train 映射物理 training；validation 映射不变。15 Red-NIR/16 VIS/25 NIR 是期望域，具体通道数、顺序、mosaic layout、值域、GT 坐标、annotation 文件、扩展名、缺失和可见性实际核实。逐域列出序列数、目标数、帧数、可监督索引、不可用原因。保留原数据，不裁掉任何合规训练/测试序列；禁止混入 HOT2020/2024/IMEC 及另划 dev/test。归一化若需拟合统计只用 training。未知波长记录 unknown，固定物理 band order，不随意 8-bit、RGB/BGR 或拼伪彩。读取原 mosaic 先重建 cube 再 crop/flip，GT 原始像素与 cube 坐标仅转换一次。

利用已实际验证的 layout 配置，依现有 CLI 构建/审计完整 manifest：
```bash
python -m scripts.build_manifest --layout /实际路径/hot2023_verified_layout.yaml --out /实际路径/hot2023_manifest.json
python -m scripts.audit_manifest /实际路径/hot2023_manifest.json --hash --decode --decoded-hash --max-bands 32
```
替换真实路径后执行；保存完整 decode、root coverage、hash、跨 split 信息、coverage.json、audit.log。源文件、解码后内容重复或同源 group 警告逐条核验：相同帧不同目标不自动等价同一任务泄漏，也不能直接忽略。当前 fail-closed，应报告具体碰撞并请求用户确认精确例外；不擅自删除任何训练/测试样本或用验证集拟合。若无异常，则无需询问，直接继续。

### 4.2 Processing / Sampler / Loader
1. Dataset 管理实际 sequence metadata/frames、band mask/wave/GT；sampler 只选择同一序列且因果的 index，processor 执行训练 crop、联合变换与监督几何。模板 0.7 首帧优先、否则随机过去可见模板（按实际旧设置复核）。固定 anchor 索引写明定义，搜索 3 distinct 严格递增，z_idx < x1 < x2 < x3；允许非连续，clip_span12、连续候选概率0.5。无需把严格帧号送给模型；不时间反转。
2. 主训练 crop 改为 CSSTrack 风格当前帧 GT 中心/尺度 jitter（仅用于生成训练裁剪）；同一 clip 模板一次采样、三个 search 分别 jitter。坐标使用本项目真实 crop spec 与 normalized cxcywh，训练时当前 GT 不送 conditioner、temporal、memory、denoise，只用于裁剪和 actor 目标。推理仍前一帧预测中心裁剪。旧 past_gt crop 兼容但不另训练。标签/空间 padding/翻转几何同步，检查 crop 像素闭环、边缘/越界、不可表示目标/负样本及位移支持；不自动重居中消除困难情况。
3. 全量训练 manifest 索引为例如 (sequence_id,last_search_idx)，每个 epoch shuffle without replacement 遍历所有 eligible indices，drop_last=False。不能按 samples_per_epoch 截断、域均衡 replacement、随意 retry 换序列或其他域。实际使用统计区分所有物理帧、合规可监督位置、eligible clip anchors、每轮实际采到的唯一 search 帧（随机上下文重复不等于遗漏 anchor）。所有物理 train sequence 均纳入清单，确保所有合规序列至少有真实训练样本，明确不可监督的初始化/边界/无效标签。不能宣称每轮枚举所有组合。短片段提供有界窗口扩大策略；若不足 3 帧，优先实现清晰 temporal_valid 的可微变长 clip（state、loss 对 pad 显式跳过），禁止重复帧假填充；无法安全支持则定量列出并请用户确认，不能静默删数据。严格不跨 split 或序列。实际覆盖用 index set/bitmap 验证 unique_seen==eligible_count，而非仅总数。
4. 模板与同一 clip 的有序搜索共享水平翻转、合法光谱增益/带 dropout 参数；保持物理波段和 mask，一致更新 cxcywh、原坐标映射、padding mask。填充到 max_bands=32 的位置始终无效且零；至少一个真实 band，波长真实未知记录 unknown。图像、GT、mask 同步变换。增强沿用 KP3 概率，不追加经验性色彩、CopyPaste 或强畸变。
5. Seed+epoch+sample index 的显式 RNG，复核 DataLoader 多 worker epoch 传播、generator/worker_init_fn 与断点恢复；保持跨 worker 样本身份可重复，不宣称所有 CUDA 运算位级一致。最后不足 batch 和 accumulation tail 不丢。训练每 epoch 输出域/序列覆盖、全部 eligible anchor 的实际 seen、搜索帧统计、失败原因。
6. Collate 使用现有 pair B,C,H,W 和 clip B,T,C,H,W 接口；zm/xm、zw/xw 与 C 维同步；target B,T,4、visible B,T 等实际字段核实。若新增 temporal_valid、debug metadata，actor 不把非 tensor 的 sidecar 当作逐 T tensor，且 pad 不贡献 state 或 loss。模型不读取当前 GT，检查 b 中 hist/hm 虽历史兼容仍不被 KPF3 前向使用。真实 batch/域形状与 dtype 输出。
7. 所有 loader/config 由 lib/train/base_functions 装配，train_script 连接 model/actor/trainer/optimizer。只建 training loader；validation 测试走独立 tracker OPE，不使用 random crop loader。保持旧入口兼容而非保留重复核心实现。抽取 base trainer 不改变旧 checkpoint 机制。I/O decode/crop/worker 优化先 profile，不做无界整库缓存。

## 5. 服务器环境与必要预检（不是消融）

### 5.1 环境核验与按需安装
在本项目实际根目录：
```bash
pwd
git status --short
conda env list
conda activate SSTtrack_newenv
which python
python -V
python -m pip --version
nvidia-smi
nvidia-smi -L
command -v nvcc && nvcc --version
df -h .
```
非交互 shell 使用真实 conda.sh 或 conda run -n SSTtrack_newenv；核验 sys.executable、sys.prefix、CONDA_DEFAULT_ENV。记录 GPU 型号/驱动/CUDA runtime、torch、ABI、compute capability、显存、磁盘、CUDA_VISIBLE_DEVICES 真实映射。当前 pyproject 要求 Python>=3.10、torch>=2.4；服务器版本必须实查（旧环境可能是 Python3.9）。不得伪装兼容或自动升级整个共享环境；先检查 API 和语法，如有无语义变化的兼容补丁实际回归。如必须改变核心版本且会破坏其他项目，先说明真实阻塞和回滚方案。普通缺包可在授权环境直接补装。安装前后保存 conda list、pip list --format=freeze、pip check、import 检查，避免含私密凭证的信息。检查 torch/numpy/yaml/PIL/scipy/tifffile/mamba_ssm/causal_conv1d 真实需要与发行版本。已有可用包不动，兼容缺包可 python -m pip install 已核验包版本；严禁无差别 pip install -U，不能替换 GPU torch 为 CPU。Mamba wheel/源码构建从官方支持的 Python/Torch/CUDA/ABI 组合选择，禁止虚构 wheel URL。无 sudo、不改系统驱动。保留实际依赖来源、安装命令退出码、异常日志和环境版本。真正运行 native Mamba CUDA forward/backward 及项目 Mixer 真实梯度；import 成功不是 kernel 成功，正式禁止 CPU/reference 后端替代 native。

### 5.2 必须执行的验收
按源审计 → 新增模块小测试 → 旧全套回归 → 数据专项 → 完整 synthetic smoke → 真实各域 GPU 训练 step → 真实序列推理 → profile → 正式训练 的顺序。任何失败定位 traceback/源码并修复重跑，不降低断言、不手造日志。预检阶段可以临时 debug 路径，正式唯一 KPF3 路径。具体新增 tests 名以下是拟新增，实际创建并运行：
- test_hierarchical_joint.py：15/16/25 波段与混合域同 batch；非法 band sentinel 不影响有效输出；波段梯度、z/x 空间顺序与子 patch merge（用可辨识索引验证）；4 joint block、每层 group prompt 的 hook/梯度；64、256、16、4、84 token 形状，动态非方形可用尺寸；空 band fail；template stem cache parity。
- test_multiconditional_decoder.py：F/Z/P/H 均参与每层真实条件 attention；扰动独立条件的单元级功能检查、梯度有限且确实更新；pos/timestep 影响实际，native spatial scans 顺逆恢复无错位；cache on/off 同输入数值一致，禁止跨 frame cache 污染；输出 B,Nx,5、x0 tanh 与 local readout、固定噪声 generator DDIM4。
- test_streaming_protocol.py：真实 Cache conv/ssm/tokens 的值、shape、dtype、前后帧状态传递；首帧 reset、新序列不泄漏、无未来帧/GT 条件；3-frame BPTT 对前帧参数/特征有梯度；context 计数逐合法帧 1、denoise 4、temporal step 不随 DDIM 增加；如果支持时序 padding，pad 的 state 不前进；禁用非预期 detach。
- test_hsi_processing.py / test_causal_sampler.py：真实三域 decode、bit depth、mosaic→cube、坐标、mask、joint augmentation、GT-jitter 与推理前预测 crop 区分、越界几何、support、短序列、因果顺序、无替换、最后小批、workers与seed、epoch resume 与数据覆盖；现有 legacy 处理回归。
- test_configuration_and_watcher.py：新 YAML 所有新增字段真正被消费，非法枚举/组合、尺寸、层数、空 mask、schema 与 override 失败；legacy variant/config/ckpt 正常读取；正式与 debug recipe 隔离；原子 checkpoint、排队与断点、不重复测试、评估完成选择校验、失败显式。
- 实际统计 named_parameters、trainable、optimizer groups、梯度/更新；排除未调用的新死参数、冻结随机模块或仍注册的旧条件参数。初始化时若不同分支有合理 0 梯度现象，实测多个有效 sample/step 并解释，不人为伪造非零。
- 现有测试直接 python -m unittest discover -s tests -v。旧测试与新增分别输出实际通过/失败；不要因新增结构重写旧测试的预期破坏兼容。
- 实际运行 scripts.make_toy --official、scripts.train_and_watch 对 experiments/debug/kpf3_smoke.yaml 做 2 个 CPU reference epoch+独立评估 smoke，仅功能测试，标为 synthetic；通过 --help 核实确切参数。已有 legacy smoke 仅回归可选，不训练旧正式模型。
- 真实 HOT2023 三域分别以实际 batch 完成 forward/backward/optimizer step、至少两个连续帧的测试；profile 时记录 GPU 峰值、NaN、保存恢复、实际 param/复杂度、全轨迹坐标稳定。最终 physical batch/grad_accum/精度/native GPU 策略再实际跑数步与开启并发评估的资源预检；使用临时目录和训练 split 的预检数据，不用 validation 调参或预训练。独立 evaluation 合同检查可在合成/训练序列做，不报告正式成绩。实际 GPU preflight 缺任何域、显存或 native kernel 不可用都不是成功。
- OPE 指标须从真实 HOT2023/HOT 可信官方评估代码核对 strict IoU threshold/初始化帧/缺失标签/归并定义。当前实现 AUC 是 21 个阈值 IoU strict > 的均值、DP20 为中心误差 <=20 像素、sequence mean 主值，另报 frame weighted，默认排除初始化帧。对相同预测与真值做对拍，若有差异同时报告明确命名的指标和协议，不说“官方一致”却未经核对。

## 6. 验收通过后，直接启动唯一 KPF3 正式训练与逐 epoch 独立测试

用户已授权正常训练和测试；不先跑 KP3，不启动旧消融脚本、不建立其他候选训练。30 epoch、seed0、NFE4 为预声明起始配置，按用户明确指示的设备/轮数更改并记录，不根据 validation 结果改变训练。核实以下实际环境路径、manifest、YAML、train/eval GPU、--help 及写盘空间后执行，示例中的路径和设备皆需替换成实测值：
```bash
conda activate SSTtrack_newenv
MANIFEST=/actual/server/hot2023_manifest.json
CFG=experiments/dmhst/hot2023/kpf3.yaml
RUN=runs/hot2023_KPF3_seed0_v047
TRAIN_GPU=cuda:0
EVAL_GPU=cuda:1
test -f "$CFG" || exit 1
test -f "$MANIFEST" || exit 1
test ! -e "$RUN" || exit 1
mkdir -p "$RUN"
PYTHON_BIN="$(command -v python)"
nohup "$PYTHON_BIN" -u -m scripts.train_and_watch \
 --manifest "$MANIFEST" --config "$CFG" --variant KPF3 --out "$RUN" \
 --epochs 30 --batch-size 4 --workers 4 --seed 0 --nfe 4 \
 --backend native --train-device "$TRAIN_GPU" --eval-device "$EVAL_GPU" \
 > "$RUN/supervisor.log" 2>&1 &
echo $! > "$RUN/supervisor.pid"
```
确保有效 config 的 train_split=train、eval.split=validation、save_every=1、search_crop_mode=gt_jitter、patch size、layers 等已经生效；正式无 --synthetic、无 debug/smoke。子进程以 sys.executable 调用相同环境。若只一块 GPU，必须先依据实测同时留足 train 与 evaluation 显存，才显式 --allow-same-device；否则报告资源阻塞，不能暗中 CPU/reference eval 或缩小主模型。如资源允许两个独立进程可同时运行；独立 watcher 顺序排队评估权重，训练无须等待每轮评估，训练结束等待剩余评估全部完成。确认 actual child PID、首个训练 step、真实 nvidia-smi、train.log/watch.log/processes.json；仅 supervisor preflight 属于未开始正式训练。

checkpoint 与 watcher 保留并强化已有机制：
- 每 epoch 完整 model/optimizer/scaler/RNG/config 等 checkpoint，临时文件后原子 rename 为不可覆盖 epoch_001.pt 等；last.pt 不是评估对象。禁止覆盖历史运行和已发布权重。
- 独立进程 watch_epochs.py 只监听最终 epoch 文件，以 epoch 顺序评估全部 validation 序列（全部域，首帧初始化，后续连续预测）且各序列 reset。测试只读取 checkpoint model，与训练状态完全独立；同一 config/manifest/seed/NFE/backend。
- 评估先写独立 partial，真实预测、逐序列 metrics、域统计、AUC、DP20、IoU、FPS/曲线、覆盖与缺失记录、配置/manifest/checkpoint SHA 校验完成后原子 publish；仅 .complete.json 才算完成。evaluation/epochs.csv 按真实完成 epoch 汇总。不得根据 validation 自动 early-stop、LR 或超参数调整，也不自动回写训练。完整逐轮结果和预声明 epoch30 报告；若再按 validation 选最佳 checkpoint，必须标明 selection-biased，没有额外盲测集。
- 断点训练从最新连续不可变 epoch 恢复，不用 last.pt 代替。实际配置/代码版本/manifest/seed/backend/NFE 与旧 run 一致；已完成评估核验哈希及协议后跳过，否则补评；异常保留日志/partial 并显式停止或按原有 supervisor 失败处理，不伪造成功。Linux 文件锁真实验证；网络存储原子语义另查。不可为弥补 watcher 失败重新偷偷训练不同配置或覆盖现有结果。
- 监视资源和数据覆盖；若 watcher 慢，保留队列和日志；训练完成后直到每个 checkpoint 的 validation 全部完成再称整项任务完成。不要等待当前轮 eval 结果来调整下一轮训练。

## 7. 最终交付与必须诚实披露的状态

提供实际修改文件清单、git diff/版本、源码证据表、完整有效 configs、训练与测试入口及运行命令、主模型训练/推理真实数据流与 shape 表、各模块参数统计、环境/数据审计、单测/GPU 预检、profile、checkpoint/评估目录/PID、train.watch 日志及逐 epoch AUC/DP20 曲线。可用 docs/KPF3_ARCHITECTURE.md、docs/KPF3_VALIDATION.md、runs/.../resolved_config.yaml、evaluation/epochs.csv 等实际文件落地，禁止写不存在路径、虚构指标或确认测试已通过。单一设计的人工超参数（深度、维度、组数量、池化尺寸、NFE）属于计划选择，不是已优化或实验证明。完成标准是可核验代码+真实执行产物；训练进行中明确正在第几轮/已测哪些 epoch，资源/数据阻塞则具体报告；不要以静态设计文档自称已经改完、训练完或优于 KP3/SOTA。此次不安排消融、对比不同 backbone 或扩散对象；已存在历史研究工具原样保留，未来是否运行由用户决定。
