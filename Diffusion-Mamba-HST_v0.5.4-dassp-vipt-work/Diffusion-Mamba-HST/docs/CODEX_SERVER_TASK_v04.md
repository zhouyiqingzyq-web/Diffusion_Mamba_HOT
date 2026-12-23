# Codex 科研服务器执行任务｜Diffusion–Mamba–HST v0.4.0 (KP3)

## 任务目标

使用独立 Diffusion–Mamba–HST 工程，选定原 KT3 为研发基准，重点验证 KP3 组级空谱提示、跨帧组级 SSM、当前状态回读、局部响应扩散目标及效率缓存。不要移植 SST-SAMTrack / BiSSTDiffTrack。禁止以 synthetic 指标冒充 HOT 指标、禁止自动打开最终测试集做选型。保留所有历史实验，不覆盖 v0.3.1。

## 1. 环境与数据

进入科研服务器用户授权的目录，解压代码；优先复用 SSTtrack_newenv，先检查 Python、torch、CUDA、mamba_ssm、causal_conv1d、驱动兼容性。实际代码需要 Python>=3.10、torch>=2.4。不擅自破坏已有环境；不兼容时先报告方案。真实 GPU 正式实验使用 native backend；reference 只做 CPU 调试，两套权重不可混用。
根据实际 HOT 文件树修改 configs/hot_layout.example.yaml 的数据路径/原生格式和波段配置，运行 manifest 构建和内容审计，完整解码抽查 15 Red-NIR、16 VIS、25 NIR。不要假设传感器马赛克顺序、波长或标签格式；未知绝对波长保留 known=false。官方 HOT2023 validation 是最终 test 时，映射为 test；从官方训练集合按序列/目标组划分独立 dev。禁止 test 数据进入训练或调参，检测交叉路径、内容 hash 和目标泄漏，人工审计可疑重复。现有 manifest 构建/审计工具参数以 --help 为准。未完成审计不得正式训练。

## 2. 预检

```bash
conda activate SSTtrack_newenv
python -m unittest discover -s tests -v
python -m scripts.make_toy --out /tmp/dmhst_toy_v04
python -m scripts.preflight --manifest /tmp/dmhst_toy_v04/manifest.json --config configs/smoke.yaml --out /tmp/preflight_toy_v04.json --device cpu --backend reference
# 完成真实数据审计后，此处替换为服务器真实 manifest 路径：
MANIFEST=/path/to/hot2023_audited.json
python -m scripts.preflight --manifest "$MANIFEST" --variants KT3 KP0 KP1 KP2 KP3 --out runs/hot2023_preflight_v04.json --device cuda --backend native --batch-size 4
```

检查每域梯度有限、状态维度以及前后帧输入响应。先在 24GB GPU 采用默认 batch_size=4、grad_accum=4（有效 16 clips；每 clip 3 搜索帧），根据真实 peak memory 再测试 batch_size=8/16 和相应 grad_accum，所有组同设定。避免暗改 frame count、patch、dim、NFE、数据增强。记录原生 CUDA backend、torch 版本与设备。若 native 安装或 AMP 不兼容，单独报告；不得偷偷切换 reference 替代科研结论。

## 3. 先运行旧四组 + 新四组

```bash
python -m scripts.run_matrix --manifest "$MANIFEST" --stage KT --out runs/hot2023_KT --device cuda --backend native --seeds 0 1 2 --nfe 1 2 4 8 --breakdown --execute
python -m scripts.run_matrix --manifest "$MANIFEST" --stage KP --out runs/hot2023_KP --device cuda --backend native --seeds 0 1 2 --nfe 1 2 4 8 --breakdown --execute
python -m scripts.summarize --runs runs/hot2023_KP --out runs/hot2023_KP/summary
```

未授权正式长训练时先运行 dry-run（去掉 --execute）。首选 HOT2023 三域统一训练；HOT2020 可作独立主消融，勿混用两个数据协议。记录 AUC、DP@20、mean IoU、按域统计、params、NFE、峰值显存、端到端/模型 FPS。NFE=1/2/4/8 的比较用相同 checkpoint。四组主效应与 interaction = KP3−KP1−KP2+KP0；三 seed 配对才做可解释置信区间，不使用 synthetic interaction 作为论文证据。

## 4. 消融阶段

```bash
python -m scripts.run_matrix --manifest "$MANIFEST" --stage KPA --out runs/hot2023_KPA --device cuda --backend native --seeds 0 1 2 --nfe 4 --breakdown --execute
# 可选项，按基础实验决定是否投入：
python -m scripts.run_matrix --manifest "$MANIFEST" --stage KPX --out runs/hot2023_KPX --device cuda --backend native --seeds 0 1 2 --nfe 4 --execute
```

KPA 包含 KT3/KP3 及组提示、组状态、当前回读、旧目标/损失配套、uniform timestep。每组重新训练。KPX 包含局部门控 FFN、光谱描述符 Mamba、域均衡、MoE、自条件；不预设这些增加模块能够提升精度。仅在基础协同实验取得可重复证据后比较其它扩散对象（原 KB 系列对照仍存在，需增加共享 KP 对象配置后再公平比较，勿直接拿旧 KB 与 KP3 混比）。

## 5. KP3 单模型训练、测试、复杂度和断点

```bash
python -m tracking.train --manifest "$MANIFEST" --variant KP3 --out runs/hot2023_kp3_seed0 --device cuda --backend native --seed 0
python -m tracking.test --manifest "$MANIFEST" --checkpoint runs/hot2023_kp3_seed0/last.pt --out runs/hot2023_kp3_seed0/dev_nfe_4 --split dev --device cuda --nfe 4
python -m tracking.profile --checkpoint runs/hot2023_kp3_seed0/last.pt --device cuda --nfe 4 --bands 25 --breakdown --out runs/hot2023_kp3_seed0/profile_cached.json
python -m tracking.profile --checkpoint runs/hot2023_kp3_seed0/last.pt --device cuda --nfe 4 --bands 25 --breakdown --disable-cache --out runs/hot2023_kp3_seed0/profile_uncached.json
```

缓存 on/off 使用同一 checkpoint；模板缓存初始化排除在稳态 profile，报告 OPE 逐帧延迟。复杂度按 15/16/25 bands 各测，FLOPs 明确为 profiler partial operator counts。断点使用原 run --resume last.pt、相同 seed/config/manifest，可延长 epochs；不要把 KP3 直接加载成旧 KT3 checkpoint。可选 checkpoint selection 只在 dev，预声明候选 epoch；锁定技术路线、NFE 和 checkpoint 之后，才用 --split test --allow-test 进行最终一次公开协议评估。

## 6. 验收

- 保持 models、train/actors、train/data、train/trainers、test/tracker、test/evaluation 分层。
- 确保组级时序 cache 每帧一次、每序列重置；DDIM 不重算 conditioner，缓存等价性测试通过。
- 无启发式可靠性阈值、无 anchor/reference box、无真值驱动在线更新、无测试集调参。
- 提交真实 manifest 审计摘要、版本配置、日志、独立 seed 评估、复杂度、消融结果，不提交原始数据、私有权重和任何未经许可的信息；无法连接 GPU 时只报告已验证 CPU 项目及阻塞。
