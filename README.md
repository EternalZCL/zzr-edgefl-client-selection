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

zzr 的开发首选是普通抽样压缩版 `short_compact`。在团队的云边端框架上，压缩模型下发与客户端回传的收益在三种数据异构度下均得到开发验证。按设备速度调整出场顺序可以减少等待，额外的得分提升未稳定复现。原 `combined` 默认行为保留。

见[传输压缩](docs/figures/zzr-transport.png)、[设备调度与配对结果](docs/figures/zzr-scheduling.png)、[实验结果与负例](docs/evaluation.md)和[复现命令](docs/reproduction.md)。团队已用过官方测试集，新的独立验收需另行设计。
