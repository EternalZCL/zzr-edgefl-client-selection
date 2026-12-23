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

当前开发候选 `aligned_polar` 沿用压缩传输和速度配对，只在云端调整每层的更新方向。在强异构条件下，12 组新开发种子的终点 Macro-F1 均高于原速度配对。固定排班时，客户端训练步数与传输量相同，云端额外计算另计实耗。速度配对本身的额外收益仍有波动。原 `combined` 默认行为不变。

见[传输压缩](docs/figures/zzr-transport.png)、[速度调度](docs/figures/zzr-speed-stability.png)、[云端更新与排班对照](docs/figures/zzr-cloud-direction.png)、[实验结果与负例](docs/evaluation.md#cloud-direction)和[复现命令](docs/reproduction.md)。团队已用过官方测试集，新的独立验收需另行设计。
