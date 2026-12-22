# Diffusion–Mamba–HST v0.3.1 科研服务器执行任务（Codex）

在全新目录解压本版。不依赖其他私有跟踪工程，不复制其源码、权重、指标。禁止未经授权传输用户数据或推送公开仓库。阅 README、docs/V031_LAYOUT.md、docs/V03_ENGINEERING.md、docs/V02_UPGRADE.md、docs/DATA_PROTOCOL.md。科研目标是实证确定 Diffusion 与 Mamba 融合方式，不预定 K3 或 KT3 胜出。

本版为工程目录重构，不改 v0.3.0 的模型数值定义。模型标准构建入口 lib/models/build.py，算法结构 lib/models/dmhst/，训练 actor lib/train/actors/dmhst.py，训练器 lib/train/trainers/trainer.py，数据 lib/data/ 与 lib/train/data/，在线跟踪 lib/test/tracker/dmhst.py，评估 lib/test/evaluation/runner.py。新命令入口 tracking.train / tracking.test / tracking.profile / tracking.fit_codec；旧 dmhst.* 仅兼容。修改源码只改 lib/ 实现，不重复在 dmhst 维护算法。旧权重 state_dict 键保持；CPU synthetic 已实测旧 KT3 checkpoint 继续训练，模型及优化器完全一致。

## 1. 环境与真实数据
记录 Python/PyTorch/CUDA/驱动/GPU/显存/Mamba 版本，验证官方 native Mamba-1 forward/backward，禁止自动降级 reference。核对 HOT2023 实际三域波段、布局、官方 X2Cube 转换和 GT 坐标。官方 validation/test 封存为 test，训练集按录制/目标组划分 dev；审计跨集合路径、字节 hash、已解码内容、源视频与坐标。缺信息停止正式实验，并报告问题。
命令（从源码根目录执行）：

    python -m unittest discover -s tests -v
    python -m scripts.build_manifest --layout configs/hot2023.local.yaml --out data/hot2023.json
    python -m scripts.audit_manifest data/hot2023.json --hash --decoded-hash
    python -m scripts.preflight --manifest data/hot2023.json --device cuda --backend native --variants K0 K1 K2 K3 KT3 --batch-size 4 --nfe 2 --out runs/preflight.json

预检是实际 train batch 及两次流式推理诊断，不形成正式权重。若 OOM 等需统一调整 microbatch/accum/crop 等，不能仅为某一组调整。明确验证 GPU AMP、native kernel、真实 train/test 坐标、状态 reset、NFE 和梯度。真实 debug 与正式 run 分开。

## 2. 先四组 K 对照，保持同设置
默认 dry-run（移除 --execute）确认每组一致。正式不用 configs/smoke.yaml。统一 seed 0/1/2、epoch/训练样本/NFE 等。

    python -m scripts.run_matrix --manifest data/hot2023.json --stage K --out runs/hot2023_K --device cuda --backend native --seeds 0 1 2 --nfe 1 2 4 8 --profile-bands 25 --breakdown --execute
    python -m scripts.summarize --runs runs/hot2023_K --out runs/hot2023_K/summary

比较 AUC、DP20、(K3−K1)−(K2−K0) 交互、配对序列 bootstrap、NFE、GPU peak、端到端 FPS/P95。另做参数和计算预算匹配；A/H 跨系列不等于单因素差异。

## 3. 跨帧 Mamba 与确定性细化对照

    python -m scripts.run_matrix --manifest data/hot2023.json --stage KT --out runs/hot2023_KT --device cuda --backend native --seeds 0 1 2 --nfe 1 2 4 8 --breakdown --execute
    python -m scripts.run_matrix --manifest data/hot2023.json --stage KR --out runs/hot2023_KR --device cuda --backend native --seeds 0 1 2 --nfe 1 2 4 --breakdown --execute

KT0–KT3 共同使用跨视频帧选择性 SSM（独立 PyTorch functional recurrence，空间 decoder Mamba 另为 native），记录实际 cache bytes 和长序列漂移。与 K 系列逐组比。KR 只做确定性重复细化，4次训练监督、推理1/2/4次；与 K2/K3 同 NFE 比，训练计算预算有差，另外匹配。真实 GPU 串行测速；不将并发 CPU smoke 时延作为速度结论。

## 4. 扩散对象及消融

    python -m tracking.fit_codec --manifest data/hot2023.json --out runs/codec.pt --device cuda --epochs 30
    python -m scripts.run_matrix --manifest data/hot2023.json --stage KB --out runs/hot2023_KB --codec runs/codec.pt --device cuda --backend native --seeds 0 1 2 --nfe 1 2 4 8 --execute
    python -m scripts.run_matrix --manifest data/hot2023.json --stage KJ --out runs/hot2023_KJ --device cuda --backend native --seeds 0 1 2 --nfe 2 4 --execute

KB response K1/K3 对照 box、latent、residual、trajectory、train-only diffusion、新 5 点语义坐标对象。codec 仅 train 且维度匹配。KJ 测 decoder bundle/扫描/局部卷积/光谱熵/时序/光谱 SSM/MoE/self-conditioning/域均衡。检查 group_mass、group_entropy、expert_dispatch，若分组均匀或部分专家不被使用，如实记录而非阈值掩盖。对选定的对象及机制重建一次一因素消融并重新训练，不能把 K3 消融直接充当另一模型结果。评估 clip_len、训练/测试裁剪分布偏差、域级与长序列泛化。

可选外部预训练：

    python -m scripts.run_matrix --manifest data/hot2023.json --variants K3_prior K3_deepprior --out runs/prior --prior-weights /path/to/trusted_vit_b16.pt --device cuda --backend native --seeds 0 1 2 --nfe 2 4

确认同源、合法、无 HOT test 污染的 12 层标准 timm 格式 ViT-B/16 权重，先 preflight 再 execute，无下载或随机权重冒充预训练。深层 taps [5,11] 与两层 cross 对应。

## 5. 开发集选择、最终测试
默认矩阵固定 last checkpoint。如采用 dev selection，预先为所有组声明相同候选 epoch、NFE，最大 dev AUC / 同分最早 epoch：

    python -m scripts.select_checkpoint --run runs/hot2023_K/K3/seed_0 --manifest data/hot2023.json --out runs/dev_select/K3/seed_0 --epochs 10 20 30 --nfe 4 --device cuda --execute

只有锁定方案、NFE、seed、选模规则后，才执行 tracking.test --split test --allow-test。与官方 HOT evaluator 核对首帧、缺失标注、坐标及聚合规则。HOT2020/2023/2024/IMEC25 实际可用数据交叉验证；属性级评估需正式属性标签。记录配置、代码版本、环境、审计、训练日志、权重、预测、原始曲线、失败负结果、真实复杂度。严禁把 synthetic 数据结果用于论文。真实数据、GPU、外部权重不可用时如实停止相应正式任务。
