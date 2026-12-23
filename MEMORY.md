# 当前工作记忆 (`MEMORY.md`)

> 仅保留当前环境、未解决问题、下一步与必要链接；阶段推进后原位替换，不累加历史时间线或长结果表。

## 当前环境

- 当前研究分支 [`codex/zzr-aligned-gain`](https://github.com/EternalZCL/zzr-edgefl-client-selection/tree/codex/zzr-aligned-gain) 包含云端更新与速度调度两阶段的代码和逐种子结果。速度调度阶段单独保留在 [`codex/zzr-speed-stability`](https://github.com/EternalZCL/zzr-edgefl-client-selection/tree/codex/zzr-speed-stability)（`27d3d9f`），前序工作见 [`codex/zzr-compact-generalization`](https://github.com/EternalZCL/zzr-edgefl-client-selection/tree/codex/zzr-compact-generalization)。沿用 `main` 的 `fce08d9` 框架，未合并到主分支或更换默认算法。
- 本机：Windows、Intel Core Ultra 5 338H、Python 3.11.17、PyTorch 2.15.0+cpu、NumPy 2.4.6。沿用 `.venv` 和 `uv.lock`，显式使用锁文件对应的阿里云镜像；命令见复现文档。
- 每次训练固定 4 CPU 线程；批次最多两个进程同时运行，结果按模拟预算比较，不比较并行负载下的墙钟速度。
- 数据缓存位于 `data/fashion_mnist/`。本轮日志为 `results/zzr_gain_*.jsonl`，旧日志包含初筛所需的 `results/zzr_speed_*.jsonl`。见[复现第 9 节](docs/reproduction.md)。已有日志时可以直接汇总，整批复跑应换用新文件名。
- 优先保留开发候选 `aligned_polar`，主对照为 `compact_aligned`。固定排班、通信和端侧训练量，云端重新分配层内更新幅度。在强异构复验中达到预定标准，另两档分布也有收益。训练、记账回放和公开入口复现均已结束，没有待续进程。见[评测第 7 节](docs/evaluation.md#cloud-direction)。
- 用户的 `docs/course-requirements.md` 中期要求修改保持原样、未纳入本轮提交；旧 HAPT 分支、历史日志和暂存草稿均保留。不要清掉这些本地内容。

## 未解决问题

- 本轮只评分 `val`。同学分支 `3d0e10d` 已记录使用官方 test 及种子 101–103、201–205，开发入口已排除这两组。不能把同一批测试图像当作全新独立数据。
- 在 α=0.1 下，随机遍历改用同一云端变换也有收益。仅切换为速度配对的贡献仍不确定。模拟器不计云端算术，已单独实测变换耗时，动态速度、真实带宽和端到端部署开销待验证。
- HAPT 与 Fashion-MNIST 的任务、模型和主指标不同；中期仍应覆盖历史 HAPT 准备与 48 维特征，不能把两套成绩直接比较。

## 下一步

1. 汇报用[云端方向与速度配对图](docs/figures/zzr-cloud-direction.png)和研究文档第 4 节。区分云端更新与排班，保留平方根变换与拉齐尚无明确优劣这一限制。
2. 正式验收前建议冻结候选和主对照，核实独立样本来源，另行登记协议和判定规则。若继续做机制研究，可比较只改卷积层或全连接层的收益和耗时。该消融尚未执行。

## 必要链接

- 长期规范：[AGENTS.md](AGENTS.md)
- 评测数字与边界：[docs/evaluation.md](docs/evaluation.md)
- 执行契约与配置：[docs/design.md](docs/design.md)
- 复现命令：[docs/reproduction.md](docs/reproduction.md)
- 研究判断、独立评估建议与中期提纲：[docs/research.md](docs/research.md)
