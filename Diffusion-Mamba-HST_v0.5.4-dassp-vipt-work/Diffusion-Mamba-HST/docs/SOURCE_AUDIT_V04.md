# v0.4.0 公开源码依据与实际迁移决策

本轮通过公开 GitHub 仓库的固定 commit 文件读取源码。只研究公开项目，不传输当前项目源码、私有实验数据或问答。下列是定位和迁移依据；提交的 KP 实现独立编写，没有打包第三方代码、数据或权重。项目组的具体论文题目与仓库可通过所列链接复核。

| 参考项目 | 已查看的固定版本源码与具体位置 | 可借鉴机制 / 此版本采用方式 |
|---|---|---|
| CSSTrack | [csstrack.py 00cccaa, HOT2020](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/models/csstrack/csstrack.py#L20-L250) | Band_selection_attn 用搜索/模板 band descriptors 交叉注意，BandSelection 排序划分三波段组；SSTAttentionFusion 在组特征与时序特征之间交互。KP 保留全波段并改用软组和对应状态槽，不复制固定波段/512dim 假设。 |
| DaSSP-Net | [vit_ce_prompt_all.py dd78e70](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/models/vipt/vit_ce_prompt_all.py#L23-L300) | FusionModule 用注意力聚合 HSI 信息，Prompt_block_New 处理多组，deep 配置逐层插入 HSI prompt。KP 采用每深度组提示、共享组内 cross-attention，不依赖 RGB 权重/3D QRNN。 |
| HyperTrack | [HyperTrack_online.py dfec0fb](https://github.com/supertyd/HyperTrack/blob/dfec0fbb02a0435a3620daf390a27c8a3739cbfc/lib/models/HyperTrack/HyperTrack_online.py#L45-L185) | 混合注意力联合进行模板/搜索交互，独立 HSI feature 路径，set_online/forward_test 复用模板 qkv。KP 仅缓存确实不依赖当前搜索的原生波段 stem，保留逐帧分组。 |
| HoTMoE | [hotmoe actor ed43b0d](https://github.com/supertyd/hotmoe/blob/ed43b0dd03fd1643d5fd136d6c1f95aeb5b27d04/lib/train/actors/hotmoe.py), [vit_prompt.py](https://github.com/supertyd/hotmoe/blob/ed43b0dd03fd1643d5fd136d6c1f95aeb5b27d04/lib/models/hotmoe/vit_prompt.py) | actor 汇总 GIoU/L1/热图与专家损失；代码检索定位 top-k 路由。KP 保持可选 group-level sparse experts 的真实 dispatch，不把 MoE 当作默认或已证明提升的模块。 |
| ODTrack | [odtrack.py 88c0a8e](https://github.com/GXNU-ZhongLab/ODTrack/blob/88c0a8e4b50faa8fe4e087f1f4b634dc78b6911d/lib/models/odtrack/odtrack.py#L20-L110) | forward 逐搜索帧传播 track_query，公开实现 detach。KP 独立可微 clip BPTT，读取历史、当前读回、输出新状态；不复制 stop-grad 或固定模板更新策略。 |
| DiffusionTrack | [diffusiontrack.py 1910ff5](https://github.com/VISION-SJTU/DiffusionTrack/blob/1910ff52ef1fd879961258a378563eba270bf983/lib/models/diffusiontrack/diffusiontrack.py#L200-L480) | encoder/decoder 分离、cosine schedule、基于噪声 box 的训练以及 DDIM 循环。公开仓库释放的是 bounding-box 版本，不声称复现论文完整版 point-set。KP 实现原生响应场 x0 去噪，缓存视觉条件并验证相同权重的 cache parity。 |
| 官方 Mamba | [mamba_simple.py e9594ce](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/modules/mamba_simple.py#L200-L300) | step/inference_cache：因果卷积缓存、输入相关 delta/B/C、离散化和状态更新。KP 原有 SelectiveStep 采用功能式可微同类递推，不直接调用官方原地 inference update；空间 native Mamba 独立，不可混用权重。 |
| ZigMa | [model_zigma.py 37d837b](https://github.com/CompVis/zigma/blob/37d837bfb787cbd2c349d8bc37596c2009443187/model_zigma.py) | 时间正弦嵌入、调制和扫描连续性；保留 KT3 已有 row/column 蛇形扫描与时间调制，未用完整图像生成网络。 |
| DiM | [normalization.py 292b228](https://github.com/tyshiwo1/DiM-DiffusionMamba/blob/292b2285de2f979cf5ac84ab90cbee20cdf1f2f3/mamba_attn_diff/models/normalization.py) | 自适应结合 time/condition scale-shift；KP 保留条件投影分离，逐帧缓存视觉 affine、不缓存 timestep。 |
| Diff-Mamba | [models/archs/model.py f0da2e3](https://github.com/maluan-ml/Diff-Mamba/blob/f0da2e3dbb4bf4c4e2a924ac3514af18bb157259/models/archs/model.py) | Gated-Dconv FFN（通道投影、深度卷积、激活分支相乘）；新 KP3_gffn 使用近似等线性参数预算的 token→2D→token 局部 FFN，继承扩散时间调制。独立消融，非主配置。 |
| HyMamba | [论文 arXiv:2509.08265](https://arxiv.org/abs/2509.08265), [作者声明仓库](https://github.com/lgao001/HyMamba) | 光谱/空间/跨层/时序 SSM 概念参考；本轮未能读取仓库实际代码，不作源码级迁移断言。 |
| DeTrack | [NeurIPS 2024 论文](https://papers.nips.cc/paper_files/paper/2024/hash/a4c680b456b9750003c8a494a5b165dc-Abstract-Conference.html) | 论文级去噪学习与内模型迭代效率参考；本轮未核实可读官方实现。KP 不声称复现 DeTrack。 |

设计原则：先保留原生谱轴和组级时序信息，再通过可学习融合条件完成扩散定位；先控制科学变量而非堆叠大量子网。公开项目参考不构成性能提升证据，真实实验应逐条验证。
