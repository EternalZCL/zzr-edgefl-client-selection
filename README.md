# Cloud-Edge-End FL (`cloud-edge-fl`)

面向云-边-端协同联邦学习的轻量化 CPU 实验框架：在固定模拟时间预算与强 Non-IID（Fashion-MNIST + `SmallCNN`）条件下，围绕**分层聚合、通信压缩、抗漂移优化**及其协同组合开展可复现迭代。

> 旧版 HAPT 客户端选择仓库完整保留在 Git 历史提交 `2148442` 中。

## 目录导航

- 长期协作与 AI 迭代规范：[AGENTS.md](AGENTS.md)
- 当前状态与下一步：[MEMORY.md](MEMORY.md)
- 课程原始要求：[docs/course-requirements.md](docs/course-requirements.md)
- 系统设计、记账契约与配置语义：[docs/design.md](docs/design.md)
- 环境配置与运行命令：[docs/reproduction.md](docs/reproduction.md)
- 评测数字、失败边界与适用条件：[docs/evaluation.md](docs/evaluation.md)
- 研究判断、中期汇报提纲与参考文献：[docs/research.md](docs/research.md)

## 代码布局

- `core/`：共享数据划分、固定模型 `SmallCNN`、云-边-端字节与时延记账器、评测器与运行引擎。
- `baselines/`：经典对照（`centralized`、`local_only`、`fedavg`、`fedprox`、`scaffold`）。
- `tracks/`：策略探索入口（`track_a_hierfl.py`、`track_b_compression.py`、`track_c_antidrift.py`、`combined.py`）。
- `configs/default.yaml`：默认数据集、网络与训练配置。
- `scripts/` 提供运行入口（`run.py`）、探路基准（`pathfind.py`）、开发实验（`dev_study.py`）、配对汇总（`summarize_study.py`）、计费回放（`check_schedule.py`）及作图脚本（`plot*.py`）。
- `tests/test_core.py`：核心记账与隔离校验。

## 当前概况

压缩模型下发和客户端回传的收益已在三种数据异构度下得到开发验证。在最新的 12 组云边端调度复验中，原速度配对 `compact_aligned` 表现最好，值得优先保留。新方案 `speed_batches` 在同一预算内完成了更多训练，相对随机遍历的提分仍有波动。两种方案均保留，原 `combined` 默认行为不变。

见[传输压缩](docs/figures/zzr-transport.png)、[速度调度复验图](docs/figures/zzr-speed-stability.png)、[实验结果与负例](docs/evaluation.md#speed-replication)和[复现命令](docs/reproduction.md)。原速度配对对两种常规对照的直接比较属于补充分析。团队已用过官方测试集，新的独立验收需另行设计。
