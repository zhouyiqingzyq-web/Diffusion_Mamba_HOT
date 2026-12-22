# v0.4.0 验收记录（仅合成数据 / CPU reference）

实际环境：PyTorch 2.7.1+cpu，Python 3.12.16；CUDA unavailable。没有下载 HOT、公开预训练权重或第三方实现。参考 backend 的参数量/速度不代表 CUDA native。以下记录都是程序执行证据而非跟踪性能结论。

| 检查 | 结果 | 证据 |
|---|---|---|
| 原有回归 + 新 KP3 测试 | 43 项通过（新增 9 项） | unit_tests.txt |
| KP 全配置，包括 4 个协同组及消融/可选项 | 合成 clip 前向、反向、推理均有限 | unit_tests.txt |
| 当前 SSM / 跨帧递推 | 当前帧及前帧 conv/ssm cache 获得梯度 | unit_tests.txt |
| 局部目标编码 | 邻近格精确还原中心/宽高，背景几何为 0；全负样本有限 | unit_tests.txt |
| 有效波段掩膜 | 无效位置填 NaN 不改变特征/cache | unit_tests.txt |
| 状态生命周期与无未来真值 | NFE=1/4 状态一致；reset；篡改首帧后 GT 不改变预测 | unit_tests.txt |
| 缓存等价性 | 相同权重、相同 RNG，缓存开关状态、预测相同；单步 conditioner，4 次去噪视觉投影一次 | unit_tests.txt |
| 旧版本精确兼容 | v0.3.1 压缩包与 v0.4.0，抽查 K0/K3/KT3/K3_spec/K3_moe/K3_sc/KB1/A3 八配置的初始化权重、损失、梯度、condition、预测、调用数和状态 | old_variants_parity.json |
| 实际 CLI 四组矩阵 | KP0/1/2/3 各运行 1 epoch，dev OPE，profile；direct NFE=1，diffusion NFE=2，单种子 | SYNTHETIC_KP_matrix.log |
| 新汇总 | KP interaction 正常生成，单 seed synthetic 仅执行检查 | summary.csv, interaction.json |
| 断点续训 | KP3 从第1 epoch checkpoint 恢复训练第2 epoch成功 | SYNTHETIC_resume.log |
| Python wheel | dmhst-0.4.0 wheel 构建并验证核心源码及配置已打包 | wheel_build.log |
| 完整尺寸、不同谱域 | 128模板/256搜索，dim128，15/16/25 bands，KT3/KP3 均返回 B×256×128、B×256×5 和有限预测，NFE=1 | SYNTHETIC_fullsize_reference.json |
| 相同 checkpoint cached/uncached profile | 两种模式运行并记录 cache bytes 与分段耗时；不作速度结论 | SYNTHETIC_KP3_profile.json, SYNTHETIC_KP3_profile_uncached.json |

完整尺寸 CPU-reference 参数量：KT3 2,921,291；KP3 3,188,555（新增 267,264，约 +9.15%）。实际 CUDA native 实现参数量需服务器复核。B=1 FP32 时序 cache 两者均为 22 KiB（conv 4×128×2、ssm 4×128×8、token 4×128）；固定模板 stem cache 最大波段默认32、8×8模板 token、dim128，对应约 1 MiB；每帧仿射投影缓存另占瞬态内存。

待进行：真实传感器帧解码与完整数据审计、HOT2023 三域实际训练与测试、HOT2020 等独立验证、CUDA 原生 Mamba 稳定性、显存与实际 batch=16、至少三种子、NFE 1/2/4/8、完整消融和跨域泛化。不得将本目录中的合成 AUC/DP、速度或 interaction 写入论文真实实验表格。
