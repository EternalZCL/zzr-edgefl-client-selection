# 当前工作记忆 (`MEMORY.md`)

> 仅保留当前环境、未解决问题、下一步与必要链接；阶段推进后原位替换，不累加历史时间线或长结果表。

## 当前环境

- 当前工作分支为 `codex/zzr-parallel-coverage`，基于已发布的 `codex/zzr-cloud-stability`（`f2d743d`），沿用 `main` 的 `fce08d9` 框架。本次续研只保存本地提交。
- 本机：Windows、Intel Core Ultra 5 338H、Python 3.11.17、PyTorch 2.15.0+cpu、NumPy 2.4.6。沿用 `.venv` 和 `uv.lock`，显式使用锁文件对应的阿里云镜像；命令见复现文档。
- 每次训练固定 4 CPU 线程；批次最多两个进程同时运行，结果按模拟预算比较，不比较并行负载下的墙钟速度。
- 数据集缓存位于 `data/fashion_mnist/`。历史开发日志为 `results/zzr_stability*.jsonl`，本次续研为 `results/zzr_parallel_*.jsonl`。新种子复验仅读取 `results/zzr_parallel_replication_*.jsonl`。完整输出留在本机，复现入口见[命令第 6 节](docs/reproduction.md)。
- 复验固定在 `4fede00`，比较了已发布的 `combined_short_decay`、无放回遍历 `short_cycle`、仅压缩 `short_compact` 和组合 `short_compact_cycle`。原 `combined` 默认行为保留。
- 用户的 `docs/course-requirements.md` 中期要求修改保持原样、未纳入本轮提交；旧 HAPT 分支、历史日志和暂存草稿均保留。不要清掉这些本地内容。

## 未解决问题

- 本轮只评分 `val`。同学分支 `3d0e10d` 已记录使用官方 test 及种子 101–103、201–205，开发入口已排除这两组。不能把同一批测试图像当作全新独立数据。
- 本轮聚焦 α=0.1。其他异构度、带宽、设备和模型上的效果仍待验证。旧版的敏感性结果不能直接套用到压缩版。
- HAPT 与 Fashion-MNIST 的任务、模型和主指标不同；中期仍应覆盖历史 HAPT 准备与 48 维特征，不能把两套成绩直接比较。

## 下一步

1. 比较方法时使用同一批开发种子，区分初筛、正式开发复验和独立评估。[配对图](docs/figures/zzr-transport.png)与研究文档第 4 节可供汇报使用。
2. 若进入正式验收，先核实独立样本来源并登记新协议、固定方法及判定规则，再重跑所需对照。

## 必要链接

- 长期规范：[AGENTS.md](AGENTS.md)
- 评测数字与边界：[docs/evaluation.md](docs/evaluation.md)
- 执行契约与配置：[docs/design.md](docs/design.md)
- 复现命令：[docs/reproduction.md](docs/reproduction.md)
- 研究判断、独立评估建议与中期提纲：[docs/research.md](docs/research.md)
