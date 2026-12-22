# 当前工作记忆 (`MEMORY.md`)

> 仅保留当前环境、未解决问题、下一步与必要链接；阶段推进后原位替换，不累加历史时间线或长结果表。

## 当前环境

- 当前在本地分支 `codex/zzr-speed-stability`，从已发布的 [`codex/zzr-compact-generalization`](https://github.com/EternalZCL/zzr-edgefl-client-selection/tree/codex/zzr-compact-generalization)（`983f2f9`）继续。沿用 `main` 的 `fce08d9` 框架和此前的[压缩研究](https://github.com/EternalZCL/zzr-edgefl-client-selection/tree/codex/zzr-parallel-coverage)。本轮没有推送、合并或更换默认算法。
- 本机：Windows、Intel Core Ultra 5 338H、Python 3.11.17、PyTorch 2.15.0+cpu、NumPy 2.4.6。沿用 `.venv` 和 `uv.lock`，显式使用锁文件对应的阿里云镜像；命令见复现文档。
- 每次训练固定 4 CPU 线程；批次最多两个进程同时运行，结果按模拟预算比较，不比较并行负载下的墙钟速度。
- 数据集缓存在 `data/fashion_mnist/`。本轮完整日志为 `results/zzr_speed_*.jsonl`。暂停时未完成的两项消融已补齐，种子 47–58 的 60 次复验均由 `607ff3b` 启动，详见[复现第 8 节](docs/reproduction.md)。已有日志时只做汇总，整批复跑应换用新文件名。
- 本批优先保留原速度配对 `compact_aligned`。全局分批 `speed_batches` 进一步减少等待，未达到预设的稳定提分标准。普通抽样 `short_compact` 与随机遍历 `short_compact_cycle` 继续作为开发对照。见[评测第 6 节](docs/evaluation.md#speed-replication)。
- 用户的 `docs/course-requirements.md` 中期要求修改保持原样、未纳入本轮提交；旧 HAPT 分支、历史日志和暂存草稿均保留。不要清掉这些本地内容。

## 未解决问题

- 本轮只评分 `val`。同学分支 `3d0e10d` 已记录使用官方 test 及种子 101–103、201–205，开发入口已排除这两组。不能把同一批测试图像当作全新独立数据。
- 压缩版已在 α=0.1、0.3、1.0 上配对比较。速度调度只验证了 α=0.1，使用已知的静态速度档。不同带宽、动态设备速度和实机开销尚未测量。
- HAPT 与 Fashion-MNIST 的任务、模型和主指标不同；中期仍应覆盖历史 HAPT 准备与 48 维特征，不能把两套成绩直接比较。

## 下一步

1. 汇报用[传输图](docs/figures/zzr-transport.png)、[速度调度复验图](docs/figures/zzr-speed-stability.png)和研究文档第 4 节。原速度配对与两种常规对照的比较在前四组后追加。保留上一阶段的回退和本轮全局分批的负例。
2. 本阶段已结束，没有遗留训练。建议下一阶段先固定原速度配对为主候选，配对两种常规对照，检验不同设备布局与异构度。正式验收另行核实独立样本来源、登记协议和判定规则。

## 必要链接

- 长期规范：[AGENTS.md](AGENTS.md)
- 评测数字与边界：[docs/evaluation.md](docs/evaluation.md)
- 执行契约与配置：[docs/design.md](docs/design.md)
- 复现命令：[docs/reproduction.md](docs/reproduction.md)
- 研究判断、独立评估建议与中期提纲：[docs/research.md](docs/research.md)
