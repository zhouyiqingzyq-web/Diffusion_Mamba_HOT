# v0.4.1 源码级工程核查（公开源，固定提交）

模型机制依据仍为 [SOURCE_AUDIT_V04.md](SOURCE_AUDIT_V04.md)：表中 DiffusionTrack、官方 Mamba、ZigMa、DiM、Diff-Mamba、CSSTrack、DaSSP-Net、HyperTrack、HoTMoE、ODTrack 的指定文件是前版已核查证据，HyMamba/DeTrack 未核实源码时仅作为论文参考。此版本没有改动 KP3 网络及损失实现，也不声称真实指标提升。

本轮再次通过 GitHub 文件读取接口获取以下完整相关函数（不是仅依据 README 或搜索摘要）：

| 公开仓库（固定提交链接） | 实际读取函数或分支 | 事实与本工程决策 |
|---|---|---|
| [CSSTrack / HOT2020 / base_trainer.py](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/lib/train/trainers/base_trainer.py) | BaseTrainer.train, save_checkpoint | 读取版本实际上每 10 epoch 保存，先 torch.save 到 .tmp，再 os.rename。不能称其原版每轮保存；本工程延续原子发布并明确 save_every=1。 |
| [CSSTrack / HOT2020 / tracking/test_epoch.py](https://github.com/hscv/CSSTrack/blob/00cccaa336183fc4a909e106b3000d5954d9e017/CSSTrack-HOT2020/tracking/test_epoch.py) | run_tracker, main | get_dataset、Tracker、run_dataset 并传入 checkpoint_path，独立权重评估；脚本内默认 epoch=30。不是自动 watcher。我们独立实现按文件到达顺序评估，不改共享 YAML。 |
| [DaSSP-Net / base_trainer.py](https://github.com/hscv/DaSSP-Net/blob/dd78e70e9abd1b3f340d442819927bef8a26c593/lib/train/trainers/base_trainer.py) | BaseTrainer.train, save_checkpoint | 每 5 epoch 调用 save_checkpoint('all')；临时文件后重命名，记录 epoch/网络/优化器等。 |
| [HyperTrack / base_trainer.py](https://github.com/supertyd/HyperTrack/blob/dfec0fbb02a0435a3620daf390a27c8a3739cbfc/lib/train/trainers/base_trainer.py) | BaseTrainer.train, save_checkpoint | 条件有 epoch % 1 == 0，因而每轮保存；临时文件重命名。 |
| [HoTMoE / base_trainer.py](https://github.com/supertyd/hotmoe/blob/ed43b0dd03fd1643d5fd136d6c1f95aeb5b27d04/lib/train/trainers/base_trainer.py) | BaseTrainer.train, save_checkpoint | save_epoch_interval、save_last_n_epoch 控制保存，默认间隔 1；临时文件重命名。 |

上述实现使用既有 trainer/actor 与独立测试入口，不构成自动异步队列或本项目的指标协议一致性证据。本工程新增的严格 split、队列、哈希校验、互斥锁、失败报告及结果原子发布属于独立的实验治理设计，不声称直接复现某项目。各文件需按固定 commit 在服务器复核。若文件不可读，标为 unavailable，不得猜测。评价指标与各 benchmark 官方脚本的初始化帧、缺失帧、阈值及聚合定义必须另行逐项对拍后才可宣称严格相同。
