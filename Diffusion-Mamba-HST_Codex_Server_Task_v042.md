# Codex 执行任务（修订版 v0.4.2）｜Diffusion–Mamba–HST：SSTtrack_newenv + HOT2023 全量训练与逐 epoch 测试

## 0. 最高优先级与实际执行要求

你是负责该独立科研工程的代码执行代理。本提示词 v0.4.2 覆盖之前的服务器任务提示词；当前代码工程仍以用户提供的 **v0.4.1** 为基线（先核实磁盘/仓库实际版本，不擅自宣称工程已升级到 v0.4.2）；以 KT3 为原始技术路线、KP3 为当前候选主模型。独立于 SST-SAMTrack、BiSSTDiffTrack。不要凭印象重新设计网络或声称 KP3 已优于其他模型。结合已核实的公开代码，检查现有实现、修复有可复现证据的问题、验证，然后实际启动正式训练与独立评估进程。仅输出建议、伪代码、dry-run 或合成数据训练不能算完成正式训练。

**本任务覆盖之前所有相冲突的环境、数据划分和执行建议：固定使用科研服务器现有 Conda 环境 `SSTtrack_newenv`；允许在该环境内按需安装缺失的项目依赖；数据集固定 HOT2023，`training/` 下全部样本参与训练，`validation/` 下全部样本用于测试/评估；不从 training 再划 dev、val，不额外寻找或增设 test。每个 epoch 保存一个不可覆盖的权重文件，另一独立进程按 epoch 顺序对它进行 HOT2023 validation 测试。** 本文中的“测试”指用户指定的 validation 集 OPE，不是额外盲测集。 validation 不参与参数训练、预训练权重选择、归一化统计拟合等。重复评估同一个 validation 所获得的最佳 epoch 不是独立盲测证据；报告完整逐轮曲线与预声明固定 epoch，若最终根据 validation 选模型必须如实披露。

保留用户已有仓库、历史 checkpoint、训练日志、原始数据及任务；只修改授权工作目录。记录 git status、当前 commit/变更和回滚方法，严禁清除历史结果或杀死其他用户进程。不得向外部平台上传或发送用户数据、当前私有源码、权重及实验细节。

## 1. 源码证据是修改的前置条件（禁止幻觉）

阅读 docs/SOURCE_AUDIT_V04.md 与 docs/SOURCE_AUDIT_V041.md 的固定提交。对计划动的每个模块逐条核查真实 .py 文件（不是标题、README、架构图、摘要、二手博客）。本地有对应公开仓库时用 git rev-parse HEAD、git show COMMIT:PATH、rg -n；如未克隆且网络可用，仅获取对应公开源码。确认许可证，借鉴机制可独立实现，不盲目复制或宣称一比一复现。

必查路线（实际 commit、路径以审计表和可读取源码为准）：
- DiffusionTrack：扩散干净状态/噪声状态、训练时间步、目标分配、DDIM 反向循环、conditioner 与 decoder 分离；注意公开仓库 box 版与论文 point-set 不等价。DeTrack 若没有真实可读官方代码，仅论文参考。
- 官方 Mamba：mamba_simple.py / step、selective scan、卷积状态、输入依赖的 delta/B/C、序列缓存、训练与推理路径；核对 native 与 reference 参数/行为边界，不将自实现 SSM 当作官方核。
- ZigMa、DiM、Diff-Mamba：实际扫描顺序与逆序映射、时间嵌入、条件化调制、局部 FFN、网络处理对象；只移植与跟踪状态相匹配的机制，不直接照搬图像生成目标。
- ODTrack：帧间 track_query 与 online state/stop-grad 语义、训练与测试的时序差异。
- CSSTrack、DaSSP-Net、HyperTrack、HoTMoE：实际波段分组、逐层提示/跨分支交互、模板和搜索编码、帧间信息传播、actor、训练 crop/sampler、测试 crop/Tracker、checkpoint/评价入口；HyMamba 源码不可读取时仅标论文参考，不补造源码。
- 工程：CSSTrack test_epoch.py 与四个 HST 的 base_trainer.py 等。实际保存间隔见 v0.4.1 审计；不得声称他们都有自动 watcher。

创建 docs/server_source_evidence.tsv，每一实际改动对应：项目/仓库 URL、commit、blob SHA（可得时）、文件、函数/类、确切行区间、实际观测、推断/本项目设计、现有模块和具体 diff、最小验证命令及实际输出路径。状态区分 verified_source / paper_only / unavailable / independent_design。访问失败就记录错误，不得写“已阅读”；缺乏依据的模块暂不修改，先保留基线。只允许证据支持的功能修正或经控制的独立消融。禁止虚构论文/引用、函数、数据路径、维度、预训练参数兼容性、GPU、指标、日志、测试通过或进程运行情况。

## 2. 模型代码逐层核查和保持科学控制

按 lib/models -> lib/train/actors -> lib/train/data -> lib/train/trainers -> lib/test/tracker -> lib/test/evaluation 顺序追踪真实调用关系，输出每层实际 shape、mask、dtype、device、状态读写时刻及对应代码。确认所有模块 genuinely called，而非只在配置或示意图出现。

- 原生波段输入、valid band mask、实际波长（未知应明确 unknown）、组级 prompt、模板与搜索条件编码；切勿将 15/16/25 波段强制伪彩丢失信息或凭空指定波长。保持软组与全波段路径。
- KP3 的空谱组级时序状态；训练允许按时序先后不连续抽帧（目前 3 搜索帧），同一序列使用过去模板，不能将未来帧/当前搜索 GT 喂给预测条件；梯度能沿组状态传播。推理逐帧、按上一帧预测中心裁剪，状态每帧更新一次、序列间重置，不能在 DDIM 内每步推进视频时间状态。
- 核实 KP3 实际扩散对象是局部五通道响应场 x0，不是 HSI 图像重建、box 历史或任意 latent。核对 x_t、时间步、视觉条件、条件 cache、输出和监督 shape；验证扩散 schedule 与推理 NFE，初始化及逐步去噪的可重复性、局部几何解码。不能把直接回归和 diffusion 用完全不同的共享特征或训练损失作虚假协同结论。
- 整体架构源于 KT3 与此前有依据的增强；原 KT3 和 KP0–KP3、KPA、KPX、KB 保留。无新的 Anchor/Reference Box、经验置信门、阈值更新长短期记忆、测试时真值回退。普通中心裁剪不等同于新增候选 anchor。
- 检验缓存 on/off 数值等价、state reset、无未来标注、native/reference 各自用途、有限梯度、参数更新、无未使用或意外冻结的关键参数，推理无训练梯度。若发生错误，保存最小复现，再实施最小修正；写回真实测试，避免故意放宽断言。
- 不随意改学习率、优化器、裁剪尺度、随机种子、clip sampling、训练轮数、loss 权重；如更改，写出实际原因和对照，统一四组配置。

## 3. 服务器环境与完整数据协议（必须实施）

### 3.1 固定复用 SSTtrack_newenv，按需安装，不另建正式训练环境

用户明确授权在 **SSTtrack_newenv** 中安装本项目缺失依赖并开展训练和测试。普通缺失包和可无冲突补装的扩展可以直接安装，无需为每个包装包另行等待确认；但不要使用 sudo、不要改系统 CUDA/驱动，不要卸载他人所需依赖，不要无差别升级 Python/PyTorch/CUDA/NumPy 及整个环境。优先复用已经可用的依赖，对核心版本替换可能破坏其他 HST 项目时，先保存环境快照、评估冲突及回滚方法；如无法非破坏性安装，则给出具体证据与必要的变更方案，请用户确认，不自行切到另一个环境开展正式实验。

在项目实际根目录运行并核验：
```bash
pwd
git status --short                 # 若不是 Git 工作树，记录实际情况
conda env list
conda activate SSTtrack_newenv
# 非交互式 shell 无法 activate 时，用 conda run -n SSTtrack_newenv
# 或通过实际 conda base 路径加载 conda.sh 后 activate；不能落回 base/system Python
which python
python -V
python -m pip --version
python -c 'import os,sys; print("env", os.environ.get("CONDA_DEFAULT_ENV")); print("prefix",sys.prefix); print("exe",sys.executable)'
nvidia-smi
nvidia-smi -L
command -v nvcc && nvcc --version
df -h .
```

检查运行的解释器真正位于该环境。记录实际环境路径、Python/PyTorch 版本、PyTorch CUDA runtime、显卡驱动、设备 compute capability、CUDA_VISIBLE_DEVICES、可用显存、磁盘与编译工具。若已安排训练设备，核验可见逻辑 GPU 编号与物理编号的映射。缺 nvcc 不自动意味着已有 CUDA wheel 无法运行；若要本地编译扩展，再检查实际构建所需编译器/toolkit。不得猜测版本。

安装前建立本地实验目录环境快照（不得记录或外传含 token/私有地址的敏感信息，必要时脱敏）：
```bash
mkdir -p runs/env_audit_v042
conda list > runs/env_audit_v042/conda_before.txt
python -m pip list --format=freeze > runs/env_audit_v042/pip_before.txt
python -m pip check > runs/env_audit_v042/pip_check_before.txt 2>&1
```

按实际源码、`requirements.txt`、`pyproject.toml`、import 和版本检查生成依赖缺失清单。这一版明确声明 Python >=3.10、torch >=2.4，普通依赖为 numpy>=1.24、PyYAML>=6、Pillow>=10、scipy>=1.10、tifffile>=2023.7；native Mamba 路径还有真实的 mamba_ssm 及其 CUDA 扩展依赖（causal_conv1d 是否需要及兼容版本按实际安装版本核实）。这些是当前工程约束，不是科研服务器已经满足的事实。现有 SSTtrack_newenv 如为 Python 3.9、旧 torch 或其他组合，不得未经测试直接更改 pyproject 版本声明，也不得谎称兼容；先核查语法/API（例如 torch.amp.GradScaler）、依赖和真实 GPU 路径，优先做有证据、无语义变更的兼容补丁及回归测试。若确实必须升级核心运行时且会影响既有项目，明确报告冲突和最小升级/回滚方案，待确认后仍在规定环境执行。

普通依赖检测（发行包名和 import 名不同；不能把 import 失败都当作没有安装）：
```bash
python - <<'CHECK_DEPS'
import importlib
import importlib.metadata as md
import sys
print(sys.executable, sys.version)
for mod,dist in [('torch','torch'),('numpy','numpy'),('yaml','PyYAML'),
                 ('PIL','Pillow'),('scipy','scipy'),('tifffile','tifffile'),
                 ('mamba_ssm','mamba-ssm'),('causal_conv1d','causal-conv1d')]:
    try:
        obj=importlib.import_module(mod)
        print(mod, 'IMPORT_OK', md.version(dist), getattr(obj,'__file__',''))
    except Exception as exc:
        print(mod, 'CHECK_NEEDED', type(exc).__name__, str(exc))
CHECK_DEPS
```

补装流程：
1. 已安装且通过版本/功能校验的包不动；逐个定位 ModuleNotFoundError（缺包）、ImportError/undefined symbol（ABI 或扩展不兼容）、版本约束不满足等真实原因。
2. 在同一解释器内使用 `python -m pip install <已核实的缺失包及兼容版本>` 或 `conda install -n SSTtrack_newenv <已核实的兼容包>`（替换占位符后再执行）；先判断已有版本依赖，必要时查看 dry-run/solver 计划，不能因一次 import 问题就整套重装。不要不加检查直接 `pip install -U -r requirements.txt`；不能让 pip 自动把已正常工作的 GPU torch 换成 CPU wheel。源码若采用 editable 安装，需要先确认元数据与所有依赖匹配，再选择 `python -m pip install -e . --no-deps`，而非无条件触发重装；项目也可从根目录通过 `python -m` 运行。
3. 对 mamba-ssm/causal-conv1d：根据实际 Python、torch、torch.version.cuda、ABI、GPU、官方源码及对应发布说明选择可信兼容的 wheel 或官方源代码构建。不得随意编造固定版本、wheel URL 或直接安装未核验的第三方二进制。若编译需要 ninja、packaging、setuptools 等，按实际错误补装；`--no-build-isolation` 仅在对应官方构建说明且现有构建依赖确认后使用。保留安装命令、来源、版本、退出码、失败日志。
4. 安装后重新运行上述 import 检查，`python -m pip check`，对比安装前后包版本和冲突；不得为“pip check 无误”强行改动无关历史包。现有项目相关依赖出现新冲突必须修复并回归，历史无关冲突据实列出。
5. 必须执行官方 native Mamba 的真实 CUDA forward、backward 和本项目 KP3 实际 native 路径测试；不能只证明 import 成功。用项目实际 Mamba 构造/参数验证 selective scan 调用、梯度有限及参数可更新。torch.cuda.is_available() 为真但 native kernel 初始化/执行失败时先修复实际原因；正式 KP3 禁止偷偷改为 `reference`、CPU 或假 CUDA。若真的无法取得依赖、网络/编译权限不足、GPU 不可用，则明确列出实际阻塞，不伪造训练已经开始。
6. 将整理后的项目运行所需依赖及实测兼容版本写入服务器本地环境记录/锁定清单（不宣称任意服务器通用）。保存 conda_after.txt、pip_after.txt、pip_check_after.txt、安装与 native GPU smoke 日志。所有训练、watcher、后续单独测试、profile 均使用同一个环境解释器；核实子进程通过 sys.executable 调度。环境未变更时也要保留检查记录。

### 3.2 唯一数据集 HOT2023：training 整体训练，validation 整体测试

查找并核实服务器上的真实 HOT2023 根目录；优先读取当前项目已有本地路径配置、数据说明及已有公开 HST 项目适配代码，必要时仅在用户授权科研数据目录进行查找，不递归扫描整个系统或其他用户数据，不臆造路径。三域统一训练和测试：15 Red-NIR、16 VIS、25 NIR 是需要核查的目标域，实际目录、通道顺序、帧数、域名与存储格式以服务器文件和真实 dataset 程序为准，不凭域名称硬编码。兼容根目录下 training/validation 再分域，或每域目录下各自 training/validation 的实际组织。不得将 HOT2020、HOT2024、IMEC 等混入 HOT2023 主实验，不自动选择其他数据。

| 物理目录 | manifest 内部 split | 用途 |
| --- | --- | --- |
| HOT2023 的所有 training 根及域 | train | 全量训练，包括全部合规序列和可用于监督的索引 |
| HOT2023 的所有 validation 根及域 | validation | 全量逐帧 OPE 测试，每个 epoch 使用同一清单 |
| 独立 dev/val/test 或随机划分 | 禁止用于本轮 | 不创建，不搜索额外测试集 |

内部 split 的 train 是用户物理目录 training 的映射；validation 仍为 validation。检查实际配置加载后的 train.train_split=train，正式评估显式 --split validation。历史实验基线中若存在 eval.split=dev（旧兼容默认）、legacy train/dev/test 或选优脚本，应核查实际调用并仅为 HOT2023 正式协议显式覆盖/最小修正；不要破坏历史实验，也不要只修改 YAML 而不核查实际评估调用。正式 supervisor 的 watcher 本来显式用 validation，仍须验证其实际运行。

逐域列出 training 与 validation 的实际物理根、序列/目标数、帧数、有效标签、GT 文件名及编码、波段格式、像素坐标、缺失帧。根据真实源码核验数据读取（原始马赛克/重建后的多波段张量、CHW/HWC、不同 dtype/bit depth、GT 扩展名与 xywh/xyxy 等）；不截断波段，不无依据强行统一 8-bit 或修改归一化。对所有实际 training 序列和可用监督样本建立 manifest，所有 validation 序列进入独立 OPE，禁止抽取 dev，禁止只用部分域或静默排除异常。禁止用 validation 拟合归一化、先验或 codec，禁止使用测试后续帧真值作为搜索中心/目标更新。仅初始化帧、缺失/无效目标、clip 历史长度等任务定义造成的不可用搜索位置须量化；训练 uniform sampler 不放回，每轮遍历所有 eligible clip/pair 索引（并非保证每轮抽中所有可能的时序组合），drop_last 不得静默丢弃末批训练样本；实际各轮记录数据/迭代/样本数，核实目录中的每个真实训练序列均有被使用机会。域均衡 replacement 不是本轮全量主协议的一部分。validation 每序列独立初始化（第一帧 GT），后续连续逐帧以上一预测中心进行裁剪，不能每隔若干帧重置真值。

使用 configs/hot_training_validation.example.yaml 作为**结构示例**建立服务器实际配置，不能照抄占位路径、波段顺序、GT 或 value_scale。若域内各自 training/validation，配置 split_roots 列举每一个真实根。程序会对已发现 GT 文件名递归检查目录覆盖；此外人工/脚本枚举全部标注及帧的实际命名，检查未知类型、嵌套布局、同一录制/不同目标、帧列表与点位单位。不能只依赖同名文件检查。
```bash
python -m scripts.build_manifest --layout /实际路径/hot2023_verified_layout.yaml --out /实际路径/hot2023_manifest.json
python -m scripts.audit_manifest /实际路径/hot2023_manifest.json --hash --decode --decoded-hash --max-bands 32
```
跨 split 原始 path、内容、解码重复或同源 group 警告须逐项查证；相同帧不同目标不是自动等价于同一任务泄漏，但须记录并请用户确认如何处理。当前程序对未解决交叉碰撞 fail closed；不得私自删除 training/validation 样本、改 split 或隐藏警告。若确认有官方合法重复，需要另行实现经过用户确认的精确例外审计，并保留原始清单；禁止宽泛忽略重复。检查完整解码、数据一致性、所有域样本、每训练序列至少一个可用样本。保存 coverage.json、audit.log 与数据清单摘要（不提交原始 HSI 数据）。

## 4. 在同一环境完成预检，排除问题后直接开始正式训练

安装依赖和修复完成后，确保 `SSTtrack_newenv` 已激活、工作目录为本项目根。下列只是最小验收流程，若既有输出目录存在，创建新的诊断目录，不覆盖历史结果。旧版 47/47 单测和 CPU synthetic 结果只能作前次记录，不代表服务器本次运行成功。先实际运行：
```bash
python -m unittest discover -s tests -v
python -m scripts.make_toy --official --out /tmp/dmhst_toy_v041
python -m scripts.train_and_watch --manifest /tmp/dmhst_toy_v041/manifest.json --config configs/smoke.yaml --variant KP3 --out /tmp/dmhst_synthetic_check_v041 --train-device cpu --eval-device cpu --epochs 2 --batch-size 2 --workers 0 --nfe 2 --backend reference --synthetic --poll-seconds 0.2
```
CPU synthetic 只验证最小流程，不属于 HOT2023 训练，也不允许出现在正式指标表中。预检错误优先根据 traceback、源码、配置及依赖实测修复并重跑；不要无限重试或绕过断言。真实 GPU：对每种实际传感器/域执行真实 batch forward/backward/optimizer step、在线至少连续两帧，核查参与训练参数、finite loss/gradient/pred、状态、显存。预检至少以最终选定 batch/AMP/native 配置运行；本工程 supervisor 自动审计并预检两个设备，但预检默认首 batch，并不代替各域覆盖；可在临时清单或按域构造 minibatch 单独检查（不能用于正式训练、更不能改官方 split）。检查真实 batch 16 是否可行；原 KT/KP 默认 physical batch=4、grad_accum=4（effective 16 clips，3 search frames/clip）；若要 physical batch 16，实测显存并相应明确 grad_accum，双方同配置。不可把 effective batch 当成实际 physical batch，不能暗改模型维度。并发必须留足显存与磁盘（所有完整 checkpoint 与评估结果逐轮保留）。先运行若干实际完整数据诊断 step 而非只 fake tensor，训练无 NaN、可保存且可恢复、OPE 无出错；保存真实日志。

核验官方 OPE 指标：本工程当前 AUC=21 个 IoU strict > 阈值的均值，DP20=中心误差 <=20 像素，主指标 sequence mean，另报 frame weighted；默认排除初始化帧、缺失目标不计分。须实际读取对应 HOT 官方评估代码/已有公开实现对拍相同预测，明确差异；未核实严禁写“官方完全一致”。若存在官方不同定义，新增明确命名的官方兼容指标并回归测试，不能无记录替换原有指标。

## 5. 验收后必须真正启动正式训练与独立逐轮评估

**用户已经授权正式训练与测试，不需要在正常安装和预检成功之后再次询问是否启动。** 在实际 GPU、环境、数据、模型、指标口径全部满足要求后直接执行。先以当前候选 KP3 进行真实 HOT2023 正式训练和独立逐 epoch 测试。以下是启动模板，变量值由**实际服务器检查**决定；30 epochs、seed 0、NFE 4 是预声明起始配置，batch 4 grad_accum 4 是基线实际配置。如用户已指定其他 epochs/设备则遵照并记录。先确认不存在同名运行和足够空间；不要复制粘贴占位符直接跑。

```bash
conda activate SSTtrack_newenv
MANIFEST=/actual/server/hot2023_manifest.json
RUN=runs/hot2023_KP3_seed0_v042
TRAIN_GPU=cuda:0
EVAL_GPU=cuda:1
mkdir -p "$RUN"
# 使用已经确认属于 SSTtrack_newenv 的解释器，子进程继承环境。
PYTHON_BIN="$(command -v python)"
nohup "$PYTHON_BIN" -u -m scripts.train_and_watch \
  --manifest "$MANIFEST" --variant KP3 --out "$RUN" \
  --epochs 30 --batch-size 4 --workers 4 --seed 0 --nfe 4 \
  --backend native --train-device "$TRAIN_GPU" --eval-device "$EVAL_GPU" \
  > "$RUN/supervisor.log" 2>&1 &
echo $! > "$RUN/supervisor.pid"
```

训练和测试必须使用实际 HOT2023 manifest，且不可携带 --synthetic 或 configs/smoke.yaml。KP3 正式训练用 native CUDA；完整权重保存频率每 epoch 一次。若同一块 GPU 仅能容纳训练而不能容纳并发测试，不要假装两个进程都正常运行或擅自降低模型规模；核实是否可安排另卡/调度资源，必要时明确阻塞。用户若只给一张卡，可在实际显存余量允许前提下通过 --allow-same-device 运行独立进程，避免同时运行多个模型矩阵。

用实际进程状态、processes.json、train.log、watch.log、nvidia-smi 核查启动状态。仅启动 supervisor（仍在 preflight）不等同实际训练 PID；必须等预检正常、确认 child 真实运行及首个训练 step/epoch 日志，提供实际 PID/日志。若单卡经并发显存核验后可行，显式 --allow-same-device；否则报告资源阻塞并等待空闲卡，不偷偷改用低精度参考后端。实际资源与原来不一致时如实说明。训练无须等待评估完成再进入下一轮；独立 watcher 顺序处理已保存 epoch，慢评估会排队，训练结束继续等剩余评估完成。

状态机制：
- trainer save_every=1，保存完整 optimizer/scaler/model 等到临时文件，原子重命名 epoch_001.pt 等，绝不覆盖已发布权重；last.pt 是便利副本，不供 watcher 使用。
- watcher 只监听最终 epoch 文件，忽略 .tmp；从 epoch 1 向后按序评估，在独立进程运行 tracking.test --split validation，结果先写私有 partial 目录，验证 metrics/序列覆盖/权重与 manifest SHA/seed/epoch/NFE 等后再原子发布，存在 .complete.json 才算成功。独立评估记录 AUC、DP20、IoU、FPS、预测、曲线、域结果及实际缺失/跳过数。
- 每轮结果汇总 evaluation/epochs.csv，按已验证 epoch 递增；不自动用 validation 控制 LR、early stop、回写训练、选型或覆盖 checkpoint。
- 恢复需同 run、同配置/seed/manifest/后端、连续 epoch 前缀，--resume 路径指向最新 immutable epoch（不是 last.pt）。已有评估逐个校验 SHA+协议后跳过，未评估者补齐；损坏/配置冲突/空缺显式失败。评估失败保留 partial 日志，不能写成功标记；supervisor 自己的训练子进程停止/记录失败。不得通过删除权重或手造 status 掩盖问题。
- 若独立 watcher 异常，查明错误、确认不存在旧进程并核对目录，再按已保存权重执行真实断点恢复或补评（不是不带 --resume 直接覆盖既有 run）。确认与原实验必需字段及 manifest SHA/seed/backend/NFE 一致。独立 watcher 可通过 --help 查看单独启动方式；需要真实 train_status 文件。文件级锁在本地支持 flock 的 Linux 文件系统上运行；网络存储语义需另验证。

## 6. 四组和后续扩散对象实验（同一套协议）

先 KP3 真实训练启动且确认独立评估正常；本轮不等待所有变体的完整研究论证才开始这项主任务，也不要同时开启多个会争抢资源的实验。资源允许后依次执行 KT0–KT3（旧 KT3 路线）和 KP0–KP3（共享增强）四组；A/B 交互效应：KP3−KP1−KP2+KP0，明确单 seed exploratory，至少 3 paired seeds 再讨论稳定性。不要拿不同 encoder、采样、训练配置、数据划分的结果直接作为 Diffusion×Mamba 协同。
```bash
# --execute 前先 dry-run 核对全部真实命令，避免重复占 GPU。
python -m scripts.run_matrix --manifest "$MANIFEST" --stage KP --out runs/hot2023_KP_v041 \
  --device "$TRAIN_GPU" --eval-device "$EVAL_GPU" --backend native --epochs 30 \
  --batch-size 4 --seeds 0 1 2 --primary-nfe 4 --nfe 1 2 4 8 --breakdown --execute
python -m scripts.summarize --runs runs/hot2023_KP_v041 --validation-epoch 30 --out runs/hot2023_KP_v041/summary
```
matrix 在官方协议下调用同一 supervisor；各 epoch 一次主 NFE 评估，最终固定 epoch 才追加其他 NFE 和 profile。direct 模型一次解码。按 15/16/25 bands、原精度和设备测参数、显存、FLOPs（operator profiler 覆盖有限要注明）、端到端 FPS 与 model-only FPS、缓存 bytes；不要用 CPU synthetic 速度作 GPU 结论。
KPA 逐项独立训练；KPX 的 balanced replacement 版本不适用全量不放回主协议，不能偷偷改变；其他选项通过 --variants 明确列出。只有四组取得真实证据后，再对 response、box、points、latent、residual、trajectory 等对象设计匹配的 KP shared encoder、同等数据/训练/预算与各自必要监督；旧 KB 对照保留但不冒充共享 KP 对象对照，latent codec 仅用 training 拟合。不得现在就断言最佳路线。

## 7. 实际运行验收、交付与诚实状态

### 7.1 Codex 必须逐项确认，不以计划替代执行

| 阶段 | 验收证据 |
| --- | --- |
| 环境 | SSTtrack_newenv 的实际 sys.executable、conda/pip 快照、缺失依赖安装结果和 native GPU forward/backward |
| 源码 | 固定提交、具体文件及函数、实际 diff、回归测试 |
| 数据 | HOT2023 实际根目录、training/validation 各域与序列/帧统计、manifest 与完整审计日志；没有第三划分 |
| 模型 | 实际各域 batch、mask、梯度、状态变化、预测、显存和指标对拍结果 |
| 启动 | supervisor/train/watch 的真实 PID、实际启动命令与 GPU、非 synthetic 首个 optimizer step/epoch 日志 |
| 保存 | epoch_001.pt 等不可覆盖权重，训练参数/epoch/manifest identity |
| 测试 | 每轮 validation 测试启动与结束日志、每序列预测、metrics.json、.complete.json，epochs.csv 对应 epoch |
| 恢复 | 一次受控恢复检查及无重复评估；故障时补评，不篡改日志或伪造成功 |

将当前超时状态（正在执行依赖安装/预检/训练/排队测试）、任务进展、日志路径及后续查看命令写入本地运行说明。不要因为第一轮训练耗时较长就人为终止任务；实际检查训练是否活跃、loss 输出、GPU 使用状态及故障；若首个 epoch 尚未保存，明确报告“训练已启动，独立评估进程正在等待权重”，不能编造首轮测试指标。最终完成标准是训练指定总 epoch 全部生成 checkpoint 且 validation 独立测试同样全部成功，并通过数量及 identity 对账。若 Codex 会话结束，nohup/服务器调度器需保持已授权任务运行，并如实记录是否存活；不能承诺未启动任务会自动运行。

### 7.2 文件及日志

在用户项目保存：source evidence、文件修改清单、真实 git diff、数据与去重审计摘要、所有单测日志、native 与三域预检输出、环境/显存记录、训练及 watcher 实际 PID、启动命令、逐轮结果表/轨迹预测/成功精度曲线、异常和未落实事项。把 finished/started/preflight/blocked/not_run 明确分开；无数据/GPU、无法访问代码、未通过测试时报告具体阻塞和实际已做内容，不伪造成功。源码证据证明可借鉴机制而非性能提升。若缺少关键条件，暂停正式训练等用户提供；不要无限编造修复或擅自改变研究目标。
