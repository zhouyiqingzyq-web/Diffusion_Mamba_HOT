# Diffusion–Mamba–HST v0.5.3 R2 (independent engineering work tree)

> **Current run, 2026-12-23:** KPF4 HOT2023 seed 0 is training in the
> independent `output/dmhst/KPF4_HOT2023_seed0_v053_R2` directory. The
> previous v0.5.2 source, checkpoints and training continue separately.
> Training uses every eligible HOT2023 `training` anchor; the independent
> watcher evaluates every `validation` sequence after each epoch. No dev split.

- [Live validation and gate status](docs/v053/validation_report.md)
- [Runbook, paths and restart rules](docs/v053/runbook.md)
- [Four-project source comparison](docs/v053/source_alignment.md) and [full non-method engineering matrix](docs/v053/non_method_alignment_matrix.tsv)
- [Confirmed fixes](docs/v053/changes.md), [frozen recipe](docs/v053/recipe_decision.md), [model boundary](docs/v053/model_boundary_diff.md), [initial IoU audit](docs/v053/pretrain_initial_iou_audit.md)

Use `/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python`. Supported
entrypoints are `python -m tracking.train --help`, `python -m tracking.test --help`,
and `python -m scripts.train_and_watch --help`. Normal startup loads
images on demand and reuses a matching completed identity audit when supplied;
full paired decode and loader sweeps are standalone on-demand diagnostics.
Epoch weights and independent OPE results are not complete until their own
status and `.complete.json` confirm publication. The old sections below are
historical and retain their original claims in the context of those versions.

# Historical README: Diffusion–Mamba–HST v0.4.1

> **v0.4.7 isolated KPF3 work tree:** The sections below describe the historical v0.4.1 package. The sole new formal model, its effective recipe and current execution state are documented in [KPF3 architecture](docs/KPF3_ARCHITECTURE.md) and [KPF3 validation/execution](docs/KPF3_VALIDATION.md). The new run is `runs/hot2023_KPF3_seed0_v047`; inspect its live supervisor status before treating any epoch as complete.

**独立高光谱单目标跟踪科研实验平台。** 原创实验代码，不依赖 SST-SAMTrack、BiSSTDiffTrack 或任何私有项目。目的不是宣称最优模型，而是受控检验 Diffusion 与 Mamba 的协同、不同扩散对象、条件注入及采样成本。

> 当前状态：CPU 参考实现已进行实际合成数据执行检查；真实 HOT 数据、官方原始传感器转换、native Mamba CUDA 内核、24GB 显存 batch=16 尚未实测。合成数据结果不能作为论文实验或真实性能结论。

## v0.4.1 当前执行协议（优先于全部历史文档）

**全量 training → train；全部 validation → validation OPE；不再划分 dev 或额外 test。** 每 epoch 发布不可覆盖、完整权重；独立 watcher 顺序评估所有权重，保留逐轮指标与预测。模型 KP3 及既有消融定义未修改。真实 GPU/HOT 尚未运行。

- [最新完整 Codex 任务](docs/CODEX_SERVER_TASK_v041.md)：源码证据、正式启动和验收。
- [新增源码核查](docs/SOURCE_AUDIT_V041.md)：4 个 HST trainer 与 CSSTrack 独立测试入口。
- [正式数据布局模板](configs/hot_training_validation.example.yaml)，实际布局由服务器核实。
- 官方入口 `python -m scripts.train_and_watch --help`；独立 watcher `python -m scripts.watch_epochs --help`。正式训练要求可用 CUDA/native，优先两个 GPU；训练与评估不同 PID。
- `evaluation/epochs.csv`、每 epoch 目录和 .complete.json、coverage.json、audit.log、preflight、processes.json、train/watch/status 日志记录全流程。没有额外 dev；旧 split 命令保留给历史版本。
- 可用 `scripts.run_matrix --eval-device cuda:1 --device cuda:0 --primary-nfe 4` 启动同协议的四组；`scripts.summarize --validation-epoch 30` 指定固定 epoch。不要将重复 validation 选型当作独立盲测。
- 兼容性：旧 checkpoint 若原 save_every=5，恢复需显式保持原配置；官方新 run 使用 save_every=1，不能覆盖原有 epoch 文件。旧 DEV/test 示例仅供历史复现，不适用于本协议。

合成流程检查（真实 HOT 需用最新任务的服务器命令）：

```bash
python -m scripts.make_toy --official --out /tmp/dmhst_toy_v041
python -m scripts.train_and_watch --manifest /tmp/dmhst_toy_v041/manifest.json --config configs/smoke.yaml --variant KP3 --out /tmp/dmhst_v041_run --train-device cpu --eval-device cpu --epochs 2 --batch-size 2 --workers 0 --nfe 2 --backend reference --synthetic
```

## v0.4.0 主线：KT3+（KP3，以下为历史说明）

本轮在用户选定 KT3 上落实以下增强，当前 CLI 默认 variant 为 **KP3**（底层 load API 默认 A0 保持兼容；旧训练须显式 --variant KT3 等）。

- 两层渐进式组级光谱提示、组级搜索特征保留，全波段残差与传感器适配不变。
- 四个槽分别观察对应光谱组，模板组描述参与 query；因果 SSM 当前读回与下一帧传播，实现当帧定位对状态的直接监督。
- 局部五通道目标响应场：仅可精确解码中心的近邻网格具有目标几何标签；背景四通道为 0；分通道归一化去噪损失。
- 训练混合均匀与默认 DDIM 采样网格时间步；原始 DDIM、4 层双向 Mamba 和 NFE 设置保留。
- 固定模板 stem cache、每帧逐层视觉 affine cache，相同权重可禁用缓存比较复杂度。
- KP0–KP3 四组基础协同；KPA 组件消融；KPX 可选局部门控 FFN、spectral SSM、balanced、MoE、自条件；旧 KT3 与各历史变体保留。

结构、尺度、目标及数据流详见 [V04_KT3_PLUS.md](docs/V04_KT3_PLUS.md)；公开源码提交定位与迁移依据见 [SOURCE_AUDIT_V04.md](docs/SOURCE_AUDIT_V04.md)；服务器训练执行见 [CODEX_SERVER_TASK_v04.md](docs/CODEX_SERVER_TASK_v04.md)。验证记录位于 validation_v04/，均为 synthetic CPU reference，真实 HOT/CUDA 尚未实测。

```bash
python -m unittest discover -s tests -v
python -m scripts.make_toy --out data/toy_v04
python -m scripts.run_matrix --manifest data/toy_v04/manifest.json --config configs/smoke.yaml --stage KP --out runs/toy_v04 --device cpu --backend reference --seeds 0 --nfe 2 --breakdown --execute
python -m scripts.summarize --runs runs/toy_v04 --out runs/toy_v04/summary
# 正式 GPU 前先审计真实 manifest，再 preflight；下例仅是 dry-run
python -m scripts.run_matrix --manifest data/hot2023.json --stage KP --out runs/hot2023_KP --device cuda --backend native --seeds 0 1 2 --nfe 1 2 4 8 --breakdown
```

## v0.3.1 工程结构重构（历史版本）

采用标准跟踪项目风格的 lib/models、lib/train/actors、lib/train/data、lib/train/trainers、lib/test/tracker、lib/test/evaluation。Actor 负责真实任务监督与时序展开；OnlineTracker 管理序列生命周期；模型与训练、评估逻辑拆分。原 dmhst/ 只保留兼容层，所有新开发在 lib/ 下进行。原配置和 checkpoint state_dict 不变。

    python -m tracking.train --help
    python -m tracking.test --help
    python -m tracking.profile --help
    python -m tracking.fit_codec --help

或直接 python tracking/train.py；原 python -m dmhst.train/evaluate/profile/fit_codec 仍兼容。批量脚本改用 tracking.*。详细目录职责和旧→新映射见 [V031_LAYOUT.md](docs/V031_LAYOUT.md)，旧文档中的历史路径应按映射查找。服务器操作见 [CODEX_SERVER_TASK_v031.md](docs/CODEX_SERVER_TASK_v031.md)。

v0.3.1 仅结构重构；CPU synthetic 回归中，84 个不依赖外部权重的变体与 v0.3.0 的配置、输入、初始化权重、损失、梯度、预测和状态精确一致，旧 KT3 checkpoint 打开与续训验证通过。实际 HOT/CUDA 待服务器验证。详见 validation_v031/。

## v0.3 新增：逐层条件 Diffusion–Mamba 与跨帧选择性状态

详见 [v0.3 研究依据及实现](docs/V03_ENGINEERING.md) 和 [服务器执行任务](docs/CODEX_SERVER_TASK_v03.md)。

- K0–K3：逐层视觉/时间条件、交替行列扫描和局部空间卷积，共享控制。
- KT0–KT3：跨视频帧真实选择性 SSM 隐状态与因果卷积历史，BPTT/在线缓存同一独立 PyTorch 递推；非官方 native CUDA cache。空间 Mamba 独立。
- KR 确定性多次细化；KB 新增5点坐标对象；KJ 组件消融、光谱 SSM、自条件化、域均衡；K3_prior 和 K3_deepprior 可选显式加载完整本地 ViT 权重。
- train 日志增加分组熵、分布、专家分发；profile 记录 cache bytes；预检及 dev checkpoint selection 工具。实测 CPU synthetic logs 在 validation_v03/。
- 真实 HOT、GPU native Mamba、24GB 显存与真实外部 pretrained 权重未验证。

CPU 验证：

    python -m unittest discover -s tests -v
    python -m scripts.make_toy --out data/toy
    python -m scripts.preflight --manifest data/toy/manifest.json --config configs/smoke.yaml --out runs/preflight.json --device cpu --backend reference
    python -m scripts.run_matrix --manifest data/toy/manifest.json --config configs/smoke.yaml --stage K --out runs/toy_k --device cpu --backend reference --seeds 0 --nfe 1 2 --execute

真实 GPU（先数据审计、GPU preflight）：

    python -m scripts.run_matrix --manifest data/hot2023.json --stage K --out runs/hot2023_K --device cuda --backend native --seeds 0 1 2 --nfe 1 2 4 8 --breakdown --execute
    python -m scripts.summarize --runs runs/hot2023_K --out runs/hot2023_K/summary

后续按 KT/KR/KB/KJ 阶段执行；latent 需要 train-only codec；可选预训练分支不混入基础对照。原 A/H 系列说明保留如下。

## v0.2 新增：增强高光谱基线（推荐下一阶段）

已独立实现基于公开 DaSSP-Net、CSSTrack、HyperTrack 和 HoTMoE 启发的原生多尺度空谱编码、联合软分组、跨域残差适配、双向模板搜索交互、因果视觉 token、anchor-free 中心偏移定位；可选组级稀疏专家与冻结本地 ViT 先验。详见 [源码学习与增强方案](docs/V02_UPGRADE.md)。

- H0/H1/H2/H3：同增强基线上的 Transformer/Mamba × Direct/Diffusion 四组。
- HB：增强基线的扩散对象成对对照，J：增强组件消融（可选 H3_prior 单独实验）。
- 原 A/B/C/D/S/E 系列保留，不能将 A→H 的组合差异归因某一模块。
- H 默认 clip_len=3，microbatch=4，grad_accum=4；GPU 实际显存需 preflight 确定。
- `validation_v02/` 保存本版实际 CPU 合成验证；原 `validation/` 是 v0.1 合成验证记录。

```bash
python -m scripts.make_toy --out data/toy
python -m scripts.run_matrix --manifest data/toy/manifest.json --config configs/smoke.yaml \
  --stage H --out runs/toy_h --device cpu --backend reference --seeds 0 --nfe 1 2 4 --execute
# 正式实验：完成数据审计、CUDA preflight 后执行
python -m scripts.run_matrix --manifest data/hot2023.json --stage H --out runs/hot2023_H \
  --device cuda --backend native --seeds 0 1 2 --nfe 1 2 4 8 --profile-bands 25 --breakdown --execute
python -m scripts.summarize --runs runs/hot2023_H --out runs/hot2023_H/summary
# H1/H3 为 response 直接/扩散对照，HB 扩散对象需先训练 codec
python -m dmhst.fit_codec --manifest data/hot2023.json --out runs/codec.pt --device cuda --epochs 30
python -m scripts.run_matrix --manifest data/hot2023.json --stage HB --out runs/hot2023_HB \
  --codec runs/codec.pt --device cuda --backend native --seeds 0 1 2 --nfe 1 2 4 8 --execute
# J 默认不包含需要外部权重的 H3_prior
python -m scripts.run_matrix --manifest data/hot2023.json --stage J --out runs/hot2023_J \
  --device cuda --backend native --seeds 0 1 2 --nfe 2 4 --execute
```

可选 H3_prior：`python -m dmhst.train --manifest data/hot2023.json --variant H3_prior --prior-weights /path/to/compatible_vit.pt --out runs/H3_prior/seed_0 --device cuda --backend native`。仅允许可信匹配的本地权重；不内置、不自动下载。正式科研执行规范见 [v0.2 Codex任务](docs/CODEX_SERVER_TASK_v02.md)。以下保留 v0.1 系列运行说明。

## 1. 运行环境

Python 3.10+，PyTorch 2.4+，NumPy、Pillow、SciPy、PyYAML、tifffile。建议在独立环境安装，先根据实际服务器 CUDA 驱动安装匹配的 GPU PyTorch，然后安装剩余依赖：

```bash
cd Diffusion-Mamba-HST
python -m pip install -r requirements.txt
# GPU 实验另行安装与本机 PyTorch/CUDA 兼容的 mamba-ssm、causal-conv1d。
# 以官方仓库 README 为准：https://github.com/state-spaces/mamba
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -c "from mamba_ssm import Mamba; print(Mamba)"
```

- `native`：使用官方 `mamba_ssm.Mamba` V1 接口，正式 GPU 实验的目标后端，不自动降级。
- `reference`：纯 PyTorch 选择性 SSM 教学/测试实现，结构与官方内核参数化不同；CPU smoke test 使用。**不能用它的速度代替 native Mamba 的速度，也不能互换检查点。**
- 在源码根目录执行 `python -m ...`。源码配置文件随 ZIP 提供。不要只安装 wheel 后丢失 configs/。

## 2. 先验证代码（不需要 HOT 或 GPU）

```bash
python -m unittest discover -s tests -v
python -m scripts.make_toy --out data/toy
python -m scripts.audit_manifest data/toy/manifest.json --hash --decoded-hash
python -m scripts.run_matrix --manifest data/toy/manifest.json \
  --config configs/smoke.yaml --stage A --out runs/toy \
  --device cpu --backend reference --seeds 0 --nfe 1 2 --execute
python -m scripts.summarize --runs runs/toy --out runs/toy/summary
```

合成数据有明确的 synthetic 标记。脚本 `--execute` 才启动真实训练；否则只显示命令。不要在正式路径使用 smoke 配置或 `--max-batches`。

## 3. 接入 HOT 数据（先审计、再训练）

1. 复制 `configs/hot_layout.example.yaml` 为实际布局文件，例如 `configs/hot2023.local.yaml`。**里面的目录、传感器名称、缩放因子均为占位示例**。根据实际目录和数据格式填写。
2. 官方训练数据按原始视频/目标录制组划分 train/dev，官方测试/validation 映射为 test。不要在官方 test 上选取模型。
3. 推荐先使用官方 X2Cube 等转换后的 HWC/CHW 原生波段立方体；原始马赛克仅在已核实传感器排列、有效像素及波段对应关系后配置。bbox 必须与重建图像坐标一致。
4. 15/16/25 波段可用同一网络，默认 max_bands=32；其他波段数按实际修改。不将高光谱伪彩 RGB 当作原生波段。

```bash
python -m scripts.build_manifest --layout configs/hot2023.local.yaml --out data/hot2023.json
python -m scripts.audit_manifest data/hot2023.json --hash --decoded-hash
```

审核工具检测重复路径、跨集合 group_id、原始字节 SHA256、已解码有效波段的精确重复及坐标越界；不同编码/近似重复、不同裁剪的同源目标仍需人工审计。详见 `docs/DATA_PROTOCOL.md`。

## 4. 第一阶段：四组基础协同实验

| ID | Mixer | Diffusion | 预测 |
|---|---|---|---|
| A0 | Transformer | 无 | 密集响应及框字段 |
| A1 | Mamba | 无 | 密集响应及框字段 |
| A2 | Transformer | DDIM | 相同张量的 x0 |
| A3 | Mamba | DDIM | 相同张量的 x0 |

统一 native-band encoder、搜索—模板匹配、训练裁剪、监督、层深、维度、训练步数等。初始设定 train batch=16、epoch=30、3 seeds；单次 GPU preflight 若超显存，请统一调整 batch/尺寸，不能只为某一组调整。两类 mixer 参数量并不严格相同；必须记录参数、实际时间，按需追加参数/计算预算匹配的实验（调整 decoder ff_mult、d_state、expand，而非改变共享 encoder）。

```bash
# 先查看实际命令（不会训练）
python -m scripts.run_matrix --manifest data/hot2023.json --stage A \
  --out runs/hot2023_A --device cuda --backend native --seeds 0 1 2 --nfe 1 2 4 8
# 确认后追加 --execute
python -m scripts.run_matrix --manifest data/hot2023.json --stage A \
  --out runs/hot2023_A --device cuda --backend native --seeds 0 1 2 --nfe 1 2 4 8 --execute
python -m scripts.summarize --runs runs/hot2023_A --out runs/hot2023_A/summary
```

分步骤单独运行：

```bash
python -m dmhst.train --manifest data/hot2023.json --variant A3 --device cuda --backend native \
  --out runs/A3/seed_0 --seed 0
python -m dmhst.evaluate --manifest data/hot2023.json --checkpoint runs/A3/seed_0/last.pt \
  --out runs/A3/seed_0/dev_nfe_4 --split dev --nfe 4 --device cuda
python -m dmhst.profile --checkpoint runs/A3/seed_0/last.pt --nfe 4 --device cuda \
  --out runs/A3/seed_0/profile_nfe4.json --flops
```

断点续训：同命令追加 `--resume runs/A3/seed_0/last.pt`。保存按 epoch；可统一延长 epochs，但实验配置、数据 manifest、seed 和 debug 范围不可变。默认不自动覆盖已有 run。

## 5. 第二阶段：扩散对象

A1/A3 同时为 B0/B2。B1、B3、B4、B5 各有同对象确定性对照 d；B6 是训练期辅助扩散、测试期确定性前向。

```bash
python -m dmhst.fit_codec --manifest data/hot2023.json --out runs/localization_codec.pt --device cuda --epochs 30
python -m scripts.run_matrix --manifest data/hot2023.json --stage B --out runs/hot2023_B \
  --codec runs/localization_codec.pt --device cuda --backend native --seeds 0 1 2 --nfe 1 2 4 8 --execute
```

只跑一部分时使用 `--variants B1d B1 B4d B4`。codec 使用训练集拟合并冻结，它只编码定位框，不等于已经学习到目标身份/光谱潜变量；B3 是可控起始版本，不能宣称完整的 TOTP 或 DiMSUM 移植。

## 6. 第三阶段：消融

`scripts.run_matrix --stage C` 条件注入（add/concat/FiLM/cross/token）；
`--stage D` 空间、光谱、因果时序 SSM 的 8 组开关；
`--stage S` raster/zigzag/单向；
`--stage E` DDIM x0/epsilon/v 以及直线 Flow Matching（Euler）。
这些预设均基于 A3 响应表示，先筛选对象后可按 `configs/base.yaml` 合理构建新的 custom 配置，不直接把所有组合拼到最终模型中。

## 7. 正式测试与统计

开发阶段冻结结构、训练预算、NFE 和种子之后，才能执行：

```bash
python -m dmhst.evaluate --manifest data/hot2023.json --checkpoint runs/A3/seed_0/last.pt \
  --split test --allow-test --nfe 4 --device cuda --out runs/A3/seed_0/test
```

默认排除初始化帧；可在全组一致的配置中包含。仅第一帧真值用于 tracker，后续当前帧裁剪只使用上一帧预测，严格 one-pass；历史输入为过去预测的 bbox。缺失/无效标注仅在评分时排除（预测仍连续进行）。实际视频帧不回溯。当前指标实现需在服务器上与官方 HOT evaluator 做数值交叉校验，不应直接宣称与基准完全等价。

每次输出:
- `run.json`、`train.jsonl`、`last.pt`、定期 epoch 检查点；
- `metrics.json`、`sequence_metrics.csv`、`curves.csv`、逐序列预测 CSV；
- 真实模型/端到端 latency、FPS、P95、decoder calls、NFE、GPU peak allocated（CPU 为 null）；
- profile 参数量、可选部分 profiler FLOPs（不是完整 GFLOPs，SSM 自定义 CUDA 可能不计）；
- `summary.csv`、`interaction.json` 按种子统计及配对 AUC 交互增益 bootstrap CI。合成结果有 synthetic 标识。

## 8. 文档与边界

- `docs/IMPLEMENTATION.md` 详细张量、扩散定义、公平性、已知风险及文献溯源。
- `docs/DATA_PROTOCOL.md` manifest 格式与数据审计。
- `docs/CODEX_SERVER_TASK.md` 服务器上可直接交给 Codex 的实验步骤。
- `validation/` 实际本地 CPU 代码验证材料；不是 HOT 实测结果。

没有包含数据集、训练权重、任何旧项目代码，也没有启用上传、外部仓库同步、自动连接远程服务器。
