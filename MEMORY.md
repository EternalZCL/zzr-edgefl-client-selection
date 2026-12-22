# 当前工作记忆 (`MEMORY.md`)

> 仅保留当前环境、未解决问题、下一步与必要链接；阶段推进后原位替换，不累加历史时间线或长结果表。

## 当前环境

- 两轮成果均已发布到同名远端研究分支。压缩研究见 [`codex/zzr-parallel-coverage`](https://github.com/EternalZCL/zzr-edgefl-client-selection/tree/codex/zzr-parallel-coverage)（`70f24e6`），后续复验与调度研究见当前分支 [`codex/zzr-compact-generalization`](https://github.com/EternalZCL/zzr-edgefl-client-selection/tree/codex/zzr-compact-generalization)（结果提交 `21f8b42`）。两轮沿用 `main` 的 `fce08d9` 框架和 `codex/zzr-cloud-stability` 的 `f2d743d` 基线。
- 本机：Windows、Intel Core Ultra 5 338H、Python 3.11.17、PyTorch 2.15.0+cpu、NumPy 2.4.6。沿用 `.venv` 和 `uv.lock`，显式使用锁文件对应的阿里云镜像；命令见复现文档。
- 每次训练固定 4 CPU 线程；批次最多两个进程同时运行，结果按模拟预算比较，不比较并行负载下的墙钟速度。
- 数据集缓存在 `data/fashion_mnist/`。历史日志为 `results/zzr_stability*.jsonl` 和 `results/zzr_parallel_*.jsonl`，本次为 `results/zzr_scope_*.jsonl`。复现命令见[第 7 节](docs/reproduction.md)。种子 35、36 的普通抽样运行跨过待机，原始实际时长保留，不用于机器速度比较。
- 开发首选仍是普通抽样压缩版 `short_compact`。`combined_short_decay` 为上一版压缩前对照，`short_compact_cycle` 为同传输下的随机遍历对照。`compact_aligned` 减少了等待，但额外提分未稳定复现。原 `combined` 默认行为保留。
- 用户的 `docs/course-requirements.md` 中期要求修改保持原样、未纳入本轮提交；旧 HAPT 分支、历史日志和暂存草稿均保留。不要清掉这些本地内容。

## 未解决问题

- 本轮只评分 `val`。同学分支 `3d0e10d` 已记录使用官方 test 及种子 101–103、201–205，开发入口已排除这两组。不能把同一批测试图像当作全新独立数据。
- 压缩版已在 α=0.1、0.3、1.0 上配对比较。速度调度只验证了 α=0.1，使用已知的静态速度档。不同带宽、动态设备速度和实机开销尚未测量。
- HAPT 与 Fashion-MNIST 的任务、模型和主指标不同；中期仍应覆盖历史 HAPT 准备与 48 维特征，不能把两套成绩直接比较。

## 下一步

1. 汇报用[传输图](docs/figures/zzr-transport.png)、[调度图](docs/figures/zzr-scheduling.png)和研究文档第 4 节。两批调度复验分别登记，合并仅作描述。
2. 已完成本阶段全部开发种子，未安排后续任务。继续研究时可按预先登记的设备布局分析反复结对与局部更新分歧的关系。若进入正式验收，先核实独立样本来源并登记新协议、固定方法及判定规则，再重跑所需对照。

## 必要链接

- 长期规范：[AGENTS.md](AGENTS.md)
- 评测数字与边界：[docs/evaluation.md](docs/evaluation.md)
- 执行契约与配置：[docs/design.md](docs/design.md)
- 复现命令：[docs/reproduction.md](docs/reproduction.md)
- 研究判断、独立评估建议与中期提纲：[docs/research.md](docs/research.md)
