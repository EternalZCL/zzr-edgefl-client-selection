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
- `scripts/`：运行入口（`run.py`）、探路基准（`pathfind.py`）、提交代码后的开发实验（`dev_study.py`）、配对汇总（`summarize_study.py`）、按需绘图（`plot.py`）。
- `tests/test_core.py`：核心记账与隔离校验。

## 当前概况

继承的云边端底座已完成基线与三条赛道探路。本轮新增 `combined_short_decay`（短本地训练、更新补偿、后段云步幅退火），开发扩种支持其相对强对照的平均提升，负例和通信代价一并保留。原 `combined` 默认行为不变，独立 test 尚未执行；完整数字、归属与适用边界见 [docs/evaluation.md](docs/evaluation.md)。
