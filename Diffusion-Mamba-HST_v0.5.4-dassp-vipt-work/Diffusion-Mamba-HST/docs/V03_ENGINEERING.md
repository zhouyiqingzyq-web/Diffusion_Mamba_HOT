# Diffusion–Mamba–HST v0.3.0：条件去噪、跨帧选择性状态与研究控制

## 1. 公开研究与实现依据

v0.3 保留 A/H/HB/J 等系列和之前的验证记录，而非预定最终技术路线。独立原创实现，不复制原项目完整网络、训练权重、数据和结果；旧 HST 源码定位详见 V02_UPGRADE.md。

| 论文及公开源码 | 本版落实 | 重要区别 |
|---|---|---|
| [Mamba](https://arxiv.org/abs/2312.00752), [Mamba-1 官方实现](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba_simple.py) | 输入依赖 delta、B、C，跨帧保留因果卷积历史与隐状态、BPTT | 新时序是独立 PyTorch 可微递推，不调用官方缓存 step CUDA；空间 mixer 可另用官方 native Mamba |
| [DiM](https://arxiv.org/abs/2405.14224), [源码](https://github.com/tyshiwo1/DiM-DiffusionMamba) | 交替行列蛇形扫描、局部二维卷积、逐层条件调制 | 每层一个空间扫描方向，不复现生成网络；不跨未来视频帧 |
| [DiffusionTrack CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Xie_DiffusionTrack_Point_Set_Diffusion_Model_for_Visual_Object_Tracking_CVPR_2024_paper.pdf), [公开实现](https://github.com/VISION-SJTU/DiffusionTrack) | 5点坐标扩散对象及直接对照 | 公共仓库说明发布 box 实现。本工程中心+四条边中点为独立语义点定义，不是精确点集复现 |
| [DeTrack NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/file/a4c680b456b9750003c8a494a5b165dc-Paper-Conference.pdf) | 确定性多次细化对照，不进行扩散采样 | DeTrack 使用不同内部 blocks 完成单模型前向去噪，本 KR 共享权重重复前向以对齐解码次数，不能冒充 DeTrack |
| [DaSSP-Net](https://www.sciencedirect.com/science/article/pii/S0031320325000494), [源码](https://github.com/hscv/DaSSP-Net) | 原生波段主路、逐层组提示、可选冻结深层 ViT 先验 | 标准 ViT 本地权重，与 ViPT prompt 结构不同 |
| [CSSTrack](https://www.sciencedirect.com/science/article/pii/S0031320325016681), [源码](https://github.com/hscv/CSSTrack) | 模板搜索联合软分组及因果帧间状态，混合连续/非连续训练 | 不用硬排序三波段分组；非物理自表达精确复现 |
| [HyperTrack](https://github.com/supertyd/HyperTrack) | 15/16/25 波段共同模型、可选域均衡采样 | 域 ID 仅用于采样，不作为预测网络输入；不预定域均衡一定更优 |
| [HoTMoE](https://doi.org/10.1109/TMM.2025.3535339), [源码](https://github.com/supertyd/hotmoe) | 继承组级稀疏小专家，记录实际分发 | 原创小专家，并非原文专家模型精确实现 |

## 2. 数据流与状态轴

原生 HSI 模板/搜索、有效波段和波长 → 多尺度 patch 投影 → 可选光谱有序 SSM → 联合软分组和全波段残差 → sensor adapter / 可选 MoE → 双向模板搜索多层交互（可选跨深度预训练特征）→ 跨帧条件 → 缓存单帧条件 → 逐层条件 Transformer/Mamba 解码 → 定位框 → 下一帧围绕上一预测裁剪。

- 空间 SSM：dmhst/decoder.py 的 ConditionalLayer，在每层使用视觉仿射和独立扩散时间调制；对密集状态进行 3×3 depthwise local 卷积、行/列蛇形交替遍历，混合后恢复栅格顺序。非密集点/框/latent/trajectory 跳过二维局部卷积；两种 mixer 均享有相同条件机制。H 历史单次条件注入保持。
- 光谱 SSM：K3_spec；dmhst/hsi.py 的 spectral_scan。对按实际波长/明确相对顺序排序的每波段空间描述符进行双向 SSM，排除无效波段，恢复原波段顺序再广播残差至 patch。模板和搜索应具有一致传感器/波段排列。
- 视频时序 SSM：KT0–KT3；dmhst/temporal.py 的 StreamingVisualSSM。K 个学习查询由当帧匹配特征聚合，上一帧 readout 参与当前特征；然后各流一次输入依赖的选择性递推：
  h_t = exp(delta_t*A)*h_(t−1) + delta_t*B_t*u_t；
  y_t = C_t*h_t + D*u_t，乘 SiLU 投影响应。
  A=-exp(A_log)，delta_t>0，SSM 状态使用 fp32；显式卷积历史 B,K,I,W−1、隐状态 B,K,I,N、readout B,K,D。BPTT 与推理同函数、无原地修改，以新 state 供下一帧读取。每个序列 reset；不含 GT box、置信阈值、短长记忆更新规则。状态与 NFE 无关。默认 K=4,I=D=128,N=8,W=3，fp32 B=1 cache = 22528 bytes =22 KiB，不包括模型/激活。AMP 会改变部分缓存 dtype。此实现 Mamba-style，不与官方 Mamba-1 参数兼容；native 空间 Mamba 独立使用。

## 3. 扩散与定位、可选先验

- K0-K3：五通道中心响应/偏移/宽高为相同定位对象；训练随机扩散时刻、DDIM clean-state x0 预测；Focal + L1 + GIoU 监督，不使用 anchor/reference boxes。
- K3_sc：self-conditioning，训练概率 .5 做一次无梯度预测 clean state，并将其 detach 后输入再预测；推理把前一步 clean state 传入下一步，无额外 NFE，训练计算增加，不是蒸馏。
- KBPd/KBP：B×5×2，中心及左/上/右/下边中点，坐标 point-.5 允许可见目标边缘超出 crop [0,1]；解码中心融合中心点和边界中心，宽高来自相对边中点。点 L1 + decoded box L1/GIoU。非密集状态按固定语义顺序；局部特征按当前坐标采样，不固定 anchor。
- KR：从零状态开始，共享同一解码器权重，无随机噪声，4次确定性细化、所有步骤监督。测试1/2/4次，按相同次数与 DDIM 比较。训练计算预算不相同，需要额外匹配。
- K3_prior/K3_deepprior：可选本地标准 ViT-B/16 先验，前者最终输出，后者采集零索引[5,11]两个深度；每个模板/搜索仅一次 frozen backbone，分层 projector 注入两层模板搜索交互。完整权重匹配检查；不内置任何真实外部权重，不下载。真权重来源、许可和数据污染在服务器核查。伪色不是标定 RGB。
- K3_moe：原组级 top-k 小专家。K 加 normalized assignment entropy 辅助（0.1 × router_weight 0.01），限制全组均匀倾向但不代表已学到物理谱簇。日志记录 group_mass、group_entropy、expert_dispatch。一次 synthetic 路由中 4 个专家仅 2 个被选中，组熵约 .95（接近均匀），**暴露出必须在真实数据检查的结构问题**，不宣称增强有效，也不自动加阈值。

## 4. 训练及推理协议

K 默认 clip_len=3、跨度12，概率 .5 选可用连续片段，否则随机有序非连续搜索帧；固定过去模板，过去有效 GT 扰动裁剪、当前 GT 仅监督。测试用上一预测裁剪，不读未来 GT。训练不是闭环预测裁剪，仍存在训练/测试差异。默认 microbatch=4、grad_accum=4（16 clip，每 clip 三帧）；24GB GPU 显存未确认，累计梯度不严格等价大 batch。K3_balanced 按 TRAIN 每域训练样本计数的倒数采样，等 epoch 样本数，有放回可能重复小域样本，均匀 clip 默认，未知域拒绝。无 test 信息。预检工具实际单 batch forward/backward/optimizer/streaming inference，不保存正式权重。选择 checkpoint 工具仅 dev，指定候选 epoch、NFE，最大 AUC，同分最早 epoch。默认 matrix 继续固定 last checkpoint。

## 5. 对照

| 阶段 | 实验 |
|---|---|
| K | K0 Transformer direct / K1 Mamba direct / K2 Transformer DDIM / K3 Mamba DDIM |
| KT | KT0–KT3 对应 K0–K3，唯一共同变化为 attention visual token→跨视频帧选择性 SSM |
| KR | K0_refine/K1_refine，和同 NFE K2/K3 比确定性细化 |
| KB | KB1d/KB1 box、KB3d/KB3 latent、KB4d/KB4 residual、KB5d/KB5 trajectory、KB6 training-time diffusion、KBPd/KBP pointset；K1/K3 为密集响应控制 |
| KJ | K3_legacy_decoder（整体 decoder）、K3_raster、K3_no_local、K3_no_entropy、K3_no_time、K3_spec、K3_moe、K3_sc、K3_balanced |
| 独立先验 | K3_prior/K3_deepprior 外部权重必须同源，显式加载 |

K/KT 各组分离评估 decoder mixer 与 diffusion，KT0 本身仍有时序 SSM，不能宣称整网无 Mamba。K→H 有多因素差异，K3_legacy_decoder 是在 K 协议下的解码器整体回退。控制参数量、训练计算、结构预算差异，再比较 AUC/DP20 与速度/显存。summarize 分别支持 A/H/K/KT 配对交互增益，固定同模型差异/训练配置/序列检查，配对 bootstrap；区分 refinement_nfe 与 diffusion_nfe；直接输出0扩散步数但实际1次 decoder call。

## 6. 复杂度和未验证边界

每帧总时间约 context + NFE × decoder + postprocess。选择性 scan 序列长度项近似线性，整网仍含模板搜索 attention、可选 ViT，不声称全网络线性。Temporal cache 随时间长度常数，但 BPTT 激活随训练 clip 长度增长；光谱 stem 仍计算 padded C。稀疏专家实际 GPU dispatch 并不保证更快。profile 输出实际 calls、trainable/total params、cache bytes、CUDA peak allocated、独立诊断 context/denoise timing、部分算子 FLOPs（非完整 GFLOPs）。测试仅 CPU 合成、独立 reference decoder，不验证 native CUDA/24GB、真实 HOT 解码评估、真实 pretrained 权重。并发 smoke 延迟仅执行检查，不能作为速度对比。
