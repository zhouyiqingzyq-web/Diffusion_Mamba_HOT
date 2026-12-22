# 实际代码验证记录（合成数据，仅用于工程测试）

## 环境
Python 3.12.16，PyTorch 2.7.1+cpu，CPU 2 线程。无可用 GPU、无 mamba_ssm CUDA 内核、无 HOT 真数据。reference SSM 不等同于官方 Mamba 性能。

## 已执行
- 12 个 unittest 测试方法，其中模型参数化测试覆盖 33 个配置：A×4/B×9/C×5/D×8/S×3/E×4。每个配置执行 loss、backward、optimizer step、无真值预测，检查有限值、NFE、形状。包括所有目标不可见、无效波段不影响响应、SSM padding 不参与状态、坐标变换、mosaic offsets、跨 split 同源检查、DDIM oracle 单元测试、严格在线不受未来标注修改影响。
- 合成数据：6 序列、36 帧，train/dev/test 各 2 序列；精确原始/解码内容审计无跨 split 重复，36 帧成功解码。5、7 个有效波段在同一模型运行。
- 第一阶段 A0/A1/A2/A3：各真实执行 1 epoch 训练、写 checkpoint、重载、严格在线 dev 推理、profile；直接组 1 decoder call，扩散组分别 1/2 NFE，共 6 个评价记录。真实合成 dev 为 2 序列、10 个计分帧/组。
- 第二阶段 B1d/B1、B3d/B3、B4d/B4、B5d/B5、B6：codec 实际训练 2 epochs，9 个模型各训练 1 epoch、checkpoint 重载、在线 dev 测试、profile，共 9 个评价记录。
- 实际运行汇总 CSV 和 bootstrap JSON（A组），profile 的部分 FLOPs 计数（不完整）已保存，带 synthetic 标识。
- E 模式的 dry-run 命令生成验证通过；C/D/S/E 未执行完整 HOT 训练。单种子与小样本合成数据的交互增益仅用于确认统计计算可运行，不能作为任何融合优劣的实验证据。

## 尚需服务器实际验证
native Mamba CUDA + GPU/AMP、真实 HOT 官方数据解码及评估对齐、实际训练 batch size=16/24GB、三随机种子、完整训练/泛化、精度速度 Pareto、配对统计。合成数据指标不用于论文，禁止填入正式 HOT 表格。
