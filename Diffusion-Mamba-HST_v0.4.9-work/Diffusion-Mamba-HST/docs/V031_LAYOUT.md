# v0.3.1 工程结构重构（不改变 v0.3.0 模型算法）

本版按常见目标跟踪科研工程的 models / train actors / data / test tracker / evaluation 分层组织。实际模型、监督、数据处理、在线状态管理和评估程序已迁入 lib/；原 dmhst/ 仅作为旧路径与命令兼容层，不保留第二份算法实现。正式新开发以 lib/ 为准。v0.2/v0.3 文档中的历史文件路径见下表映射。

## 1. 主目录

    lib/
    ├── config/                 # 统一配置解析
    ├── data/                   # 训练/测试共享的 manifest, 原生数据读取, 裁剪
    ├── models/
    │   ├── build.py             # 唯一共享模型构建入口
    │   └── dmhst/
    │       ├── tracker.py       # 网络组装、条件、去噪、定位输出
    │       ├── backbones/       # legacy, hsi, spatial_prior
    │       ├── layers/          # mixer, temporal
    │       ├── decoders/        # conditional, diffusion, legacy
    │       └── heads/           # box_codec
    ├── train/
    │   ├── actors/              # BaseActor, DMHSTActor
    │   ├── data/                # dataset, augmentation, sampler
    │   ├── trainers/            # trainer, 优化器/累积/AMP/checkpoint
    │   └── fit_codec.py
    ├── test/
    │   ├── tracker/             # OnlineTracker: initialize, track
    │   ├── evaluation/          # runner, metrics
    │   └── analysis/            # profile
    └── utils/                  # box_ops, runtime
    tracking/                   # train/test/profile/fit_codec CLI
    configs/                    # A/H/K/KT/KR/KB/KJ 原配置及 smoke
    scripts/                    # matrix、manifest、审计、preflight、dev选模、汇总
    dmhst/                      # 旧公共 API 与 CLI 兼容层
    tests/                      # 原有测试与结构/actor/online测试
    validation_v031/            # 本版回归验证

## 2. 分层职责和调用关系

训练：tracking.train → trainer.run → make_model → DMHSTActor(batch) → Tracker.context/denoise → actor 目标构造、监督与时序展开 → loss/status → trainer optimizer。
Actor 真实承担 response_target、target、box_loss、loss_frame、clip BPTT、随机扩散时刻/噪声、自条件化、确定性细化以及辅助损失。返回 (loss, status)，status 包含 detached loss 及原有 per-frame group/expert diagnostics；不持有独立可训练参数、不更新优化器、不读 dev/test。Trainer 仍负责 batch 采样、AMP、梯度累积、梯度裁剪、日志/断点、优化器。旧 Tracker.loss/target/box_loss 等委托 Actor 以兼容已写测试/旧 API。

测试：tracking.test → evaluation.runner → load_tracker / make_model → OnlineTracker.initialize(first_box) → OnlineTracker.track(index) → 网络 predict → crop 坐标恢复 → evaluator OPE。OnlineTracker 持有模板、上一预测、history、时序状态和 RNG，initialize 重置。只保留去掉 boxes/valid/gt/absence 的序列读取元信息，按连续帧号 track，后续不接受 GT。评估模块才访问全序列标注。保留原有 track_sequence 函数和输出格式。

模型参数属性名、模块注册顺序、优化器参数顺序、state_dict 键保持不变；模型配置 YAML、不变的监督和训练语义保持。仅分离文件、职责和创建新的 OnlineTracker 生命周期。参数数字、精度或运行速度不应因重构被当作新算法贡献。

## 3. 文件迁移映射

| v0.3.0旧路径 | v0.3.1 实现路径 |
|---|---|
| dmhst/model.py | lib/models/dmhst/tracker.py；backbones/legacy.py；layers/mixer.py；decoders/legacy.py；heads/box_codec.py；lib/utils/box_ops.py；lib/train/actors/dmhst.py |
| dmhst/hsi.py | lib/models/dmhst/backbones/hsi.py |
| dmhst/spatial_prior.py | lib/models/dmhst/backbones/spatial_prior.py |
| dmhst/temporal.py | lib/models/dmhst/layers/temporal.py |
| dmhst/decoder.py | lib/models/dmhst/decoders/conditional.py |
| dmhst/diffusion.py | lib/models/dmhst/decoders/diffusion.py |
| dmhst/data.py | lib/data/manifest.py, hsi_reader.py, processing.py；lib/train/data/dataset.py, augmentation.py, sampler.py |
| dmhst/train.py | lib/models/build.py；lib/train/actors/dmhst.py；lib/train/trainers/trainer.py |
| dmhst/evaluate.py | lib/test/tracker/dmhst.py；lib/test/evaluation/runner.py |
| dmhst/metrics.py | lib/test/evaluation/metrics.py |
| dmhst/profile.py | lib/test/analysis/profile.py |
| dmhst/config.py | lib/config/config.py |
| dmhst/utils.py | lib/utils/runtime.py |
| dmhst/fit_codec.py | lib/train/fit_codec.py |

## 4. 入口

推荐从源码根目录执行：

    python -m tracking.train --help
    python -m tracking.test --help
    python -m tracking.profile --help
    python -m tracking.fit_codec --help

也支持直接 python tracking/train.py 等（直接脚本引导处理 stdlib profile 命名冲突）；旧 python -m dmhst.train/evaluate/profile/fit_codec 参数仍有效。matrix 和 checkpoint selection 默认调用 tracking 新入口。脚本参数和实验配置不变。pyproject 已配置 lib/dmhst/tracking/scripts 发现及 configs YAML 打包，实测 wheel 在独立安装目录能构建模型。

## 5. 验证边界

- 完整 CPU synthetic unittest；旧版所有测试仍运行，新增 actor 直接训练、旧 API 梯度一致、在线生命周期及直接 CLI。
- v0.3.0 与本版同随机种子、同输入、同 CPU reference 后端对 84 个不需要外部 pretrained 的变体逐项比较配置、输入、参数、loss、梯度、预测、时序 state 及 NFE；逐项精确相同。
- 用原 v0.3.0 训练 KT3 checkpoint，v0.3.1 在线预测 CSV 与旧版逐字节相同；同检查点延长到 epoch2，模型和 optimizer state 精确相同。验证仅在该 synthetic 例。
- 未进行 GPU 原生 Mamba/真实 HOT 数据试验；本版为工程重构而非精度提升。外部预训练分支仍只测试 mock 权重/旧有加载机制。

复查 parity 可通过在旧版和新版源码根分别设置 PYTHONPATH 为当前目录，调用 validation_v031/parity_probe.py，传入同一 synthetic manifest 与不同输出文件。不要把 smoke 数据写入论文 benchmark。
