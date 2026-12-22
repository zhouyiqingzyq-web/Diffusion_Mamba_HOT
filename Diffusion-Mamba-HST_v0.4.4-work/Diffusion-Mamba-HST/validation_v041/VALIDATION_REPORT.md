# v0.4.1 本地执行验收（不是 HOT 实验）

真实运行环境：Python 3.12.16、PyTorch 2.7.1+cpu、torch.cuda.is_available()=False、device_count=0；没有可用 nvidia-smi 或 /data 下科研数据。所有本地训练、评估、速度、指标、seed 对照均为合成数据 + CPU reference，只证明流程，不证明模型真实表现。

- 全部 47 个 unittest 通过（原 43 + 4 个官方协议新测试），见 unit_tests.txt。
- 生成明确合成的 training/validation 两划分：各 2 序列 12 帧；总 24 帧完整解码与 raw/decoded hash 审计通过。KP3 smoke clip_len=3 时每轮 6 个 eligible clip 索引，全部遍历。不存在独立 dev/test。
- 实际执行 KP3 2 epoch 双进程训练与评估，随后从 immutable epoch_002 恢复到 3，逐轮评估输出均成功；原先完成的 epoch 1/2 经 SHA 和协议复查后跳过。逐轮 CSV 与 train/watch 日志可复核。
- 重启 watcher 同配置时确实跳过 3 个已完成结果；改变 NFE 故意引发 identity mismatch，非零退出。损坏 checkpoint 故意引发 eval failure，非零退出且无 .complete marker。缺失 epoch + 临时文件的失败路径由单测验证。
- 同一新协议下实际运行 KP0/KP1/KP2/KP3 各 1 个 epoch、seed=0、主要 NFE=2（direct=1），4 个 supervisor 均成功；固定 epoch summary/interaction 脚本成功。合成 AUC/DP/FPS 绝不解释为 HOT 性能或真实协同证据。
- 原 v0.4.0 模型代码与结构未修改（见变更清单）；未核验 native CUDA、每个真实域的梯度和显存、真实 HOT 数据目录或官方指标一致性。正式训练需服务器和通过最新 Codex 任务的全部前置条件。现有 audit 对未解决跨 split 重复 fail closed，已知 GT 名称之外的标注需额外实际枚举。
- Linux 文件级锁及原子 rename 在本地已验证；共享网络文件系统行为需要服务器核实。所有既有 checkpoint 保留，每轮保存将增加磁盘占用。
