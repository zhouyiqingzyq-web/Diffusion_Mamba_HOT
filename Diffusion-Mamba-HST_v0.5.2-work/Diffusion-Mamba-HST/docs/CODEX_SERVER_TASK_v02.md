# Diffusion–Mamba–HST v0.2.0 科研服务器执行任务（Codex）

将新版工程解压至新目录，不更改其他项目。严格依据本项目 `docs/V02_UPGRADE.md` 及已实现源码执行，禁止从私有跟踪工程搬用源码、权重、测试结果，禁止在连接外部服务时发送用户私有数据。

## A. 启动与审计

1. 记录 Git commit（若使用私有仓库）、Python/CUDA/驱动/PyTorch/mamba_ssm/causal_conv1d、GPU型号和显存。先真实执行 native Mamba forward/backward；参考 CPU 实现不能替代正式 CUDA。
2. 核对 HOT2023 三域的真实波段与传感器排列（15 Red-NIR、16 VIS、25 NIR，仅在真实元数据证实后使用）；核对 HOT2020/2024/IMEC25 实际可用数据。加载官方数据转换器生成原生 cube 后再做 manifest；不把伪彩三通道当作全部原生波段。保留官方 validation/test 作为 sealed test；训练集按原始录制/目标分组切出 dev。执行原始哈希、decoded hash、序列/目标来源、GT 坐标审计，检查潜在泄漏。缺信息明确报告。
3. 运行 `python -m unittest discover -s tests -v`，再运行 H synthetic smoke。正式真实 preflight 以独立 debug 目录执行 H0–H3 同设定小批量训练、验证 loss、梯度、clip、波段掩码、状态清空、NFE、显存及训练/推理一致性；不得把 debug 结果当正式实验。若需改 batch/尺寸/训练量，全部对照统一修改，先报告干预。
4. 验证每条推理序列仅初始化 GT 进入模型；后续 crop 围绕上一预测；visual state 每帧更新而非每 NFE 更新；没有显式阈值/可靠性门/anchor box。训练用过去 GT 扰动裁剪是训练标签，不能偷用当前 GT 构造条件。对照官方 evaluator 的缺失标注、首帧及聚合约定。

## B. 第一批：增强四组基础协同实验（不得跳过）

先运行以下命令的 dry-run（移除 --execute），核实每组一致设置再运行。当前 H 默认 microbatch=4、累计4、clip_len=3；并不保证真实24GB显存。根据 preflight 的统一配置复制到本地 yaml，训练预算、seed、dev 序列严格锁定。正式实验不得使用 smoke.yaml。

```bash
python -m scripts.run_matrix --manifest data/hot2023.json --stage H \
  --out runs/hot2023_H --device cuda --backend native --seeds 0 1 2 --nfe 1 2 4 8 \
  --profile-bands 25 --breakdown --execute
python -m scripts.summarize --runs runs/hot2023_H --out runs/hot2023_H/summary
```

记录 (H3-H1)-(H2-H0) AUC interaction、各组 AUC/DP20、每个种子和序列输出、bootstrap CI、NFE、模型/端到端 FPS、P95、显存、参数量和辅助统计。完整 native FLOPs 未支持，不报告不完整 profiler 为 GFLOPs。附加匹配 decoder 参数、延迟或训练预算的独立对照；与直接多层/多次 refinement 对照以区分普通迭代与真正扩散收益。H 系列一般成本高于原 A；A0–A3 可额外进行，不与 H 混作单因素因果结论。

## C. 第二批：扩散对象

```bash
python -m dmhst.fit_codec --manifest data/hot2023.json --out runs/codec.pt --device cuda --epochs 30
python -m scripts.run_matrix --manifest data/hot2023.json --stage HB --out runs/hot2023_HB \
  --codec runs/codec.pt --device cuda --backend native --seeds 0 1 2 --nfe 1 2 4 8 --execute
python -m scripts.summarize --runs runs/hot2023_HB --out runs/hot2023_HB/summary
```

响应对象 H1/H3 与 HB1d/HB1、HB3d/HB3、HB4d/HB4、HB5d/HB5 配对，HB6 为仅训练期扩散。codec 独立只使用 train；若本地修改 latent_dim/candidates，codec 拟合需要同配置。不要默认判定框/响应/latent/轨迹任何一个更优。使用 dev 决策，NFE 不使用 test 选择。

## D. 组件消融与泛化

```bash
python -m scripts.run_matrix --manifest data/hot2023.json --stage J --out runs/hot2023_J \
  --device cuda --backend native --seeds 0 1 2 --nfe 2 4 --execute
```

J 变体固定以 H3 为参照：是否联合分组、sensor adapter、时间 token、多尺度、交互深度、中心定位与 MoE，另有整体 legacy bundle。若 HB 对象为冠军，需要按冠军对象重建同等配置的一次一个因素消融，禁止把 H3 消融直接冒充其结果。每个消融重新训练，不在推理时临时删除模块。检查 group mass、assignment entropy、组间相似度、专家利用率、各域性能和 OOM；当前 group/expert 统计在 model.context()['stats'] 中，正式统计可加只读采样观测，不能改训练计算图。若出现状态漂移，应通过更长/更大跨度 clip 或完整序列训练验证；不要引入启发式阈值。

可选冻结 ViT：先确认本地权重来源、许可证、训练数据无 HOT test 污染、标准 ViT-B/16 结构与本工程匹配，否则不运行 H3_prior。先 dry-run：
```bash
python -m scripts.run_matrix --manifest data/hot2023.json --variants H3_prior --out runs/prior \
  --prior-weights /path/to/compatible_vit.pt --device cuda --backend native --seeds 0 1 2 --nfe 2 4
```
追加 --execute 需实测显存且与 H3 同数据设置。严禁把部分加载、随机权重或伪色当作经验证的 RGB 先验。

## E. 正式测试和报告

在 dev 锁定方案、选模、NFE、seed 后才用 `dmhst.evaluate --split test --allow-test`。统一 HOT2020/2023/2024/IMEC25 实际可用数据集和 OPE 评估标准，记录域、属性级表现及可视化（另行读取正式属性标签）。导出配置、权重、日志、逐帧预测、指标、曲线、复杂度统计、样本/序列统计、审计与环境版本；记录失败/负结果，不捏造、高估或套用 synthetic 结果。若数据/驱动/权重不可用，停止相应正式实验并明确未完成事项。除非用户明确授权，不创建/推送公开仓库，不修改其他工程。
