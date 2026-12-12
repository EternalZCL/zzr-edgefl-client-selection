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
- `scripts/`：运行入口（`run.py`）、探路基准（`pathfind.py`）、开发实验（`dev_study.py`）、配对汇总（`summarize_study.py`）、曲线与配对图（`plot.py`、`plot_transport.py`）。
- `tests/test_core.py`：核心记账与隔离校验。

## 当前概况

继承的云边端框架已完成基线与三条赛道探路。zzr 当前的开发首选是 `short_compact`。它在短步数退火方案上压缩模型下发与客户端回传，保留普通抽样。强制遍历客户端的额外收益未稳定复现。原 `combined` 默认行为保留。见[新种子配对图](docs/figures/zzr-transport.png)、[实验结果与负例](docs/evaluation.md)和[复现命令](docs/reproduction.md)。本分支只报告开发验证，团队已用过官方测试集，新的独立验收需另行设计。
