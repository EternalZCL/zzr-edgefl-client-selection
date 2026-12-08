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
- 研究判断、赛道方向与参考文献：[docs/research.md](docs/research.md)

## 代码布局

- `core/`：共享数据划分、固定模型 `SmallCNN`、云-边-端字节与时延记账器、评测器与运行引擎。
- `baselines/`：经典对照（`centralized`、`local_only`、`fedavg`、`fedprox`、`scaffold`）。
- `tracks/`：策略探索入口（`track_a_hierfl.py`、`track_b_compression.py`、`track_c_antidrift.py`、`combined.py`）。
- `configs/default.yaml`：默认数据集、网络与训练配置。
- `scripts/`：运行入口（`run.py`）、探路基准（`pathfind.py`）、按需绘图（`plot.py`）。
- `tests/test_core.py`：核心记账与隔离校验。

## 当前概况

当前以zzw使用Gemini重构的`fce08d9`为迭代底座。ghj在固定尾窗模型平均与FP16云下行基础上，
完成端边双向FP16传输及云同步间隔消融，并冻结后追加五个新随机种子的确认。
质量、尾部公平性与WAN/LAN通信取舍见[评测与边界](docs/evaluation.md)，命令见[复现说明](docs/reproduction.md)。
