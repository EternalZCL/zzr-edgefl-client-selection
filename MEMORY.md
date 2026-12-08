# 当前工作记忆 (`MEMORY.md`)

> 仅保留当前环境、未解决问题、下一步与必要链接；阶段推进后原位替换，不累加历史时间线或长结果表。

## 当前环境

- 当前工作分支：`codex/zzr-cloud-stability`，继承同学重构的 `fce08d9`；用户已授权推送本轮成果到该研究分支，main 与 Champion 保持不变。
- 本机：Windows、Intel Core Ultra 5 338H、Python 3.11.17、PyTorch 2.15.0+cpu、NumPy 2.4.6。沿用 `.venv` 和 `uv.lock`，显式使用锁文件对应的阿里云镜像；命令见复现文档。
- 每次训练固定 4 CPU 线程；批次最多两个进程同时运行，结果按模拟预算比较，不比较并行负载下的墙钟速度。
- 数据集缓存：`data/fashion_mnist/`。完整研究日志：`results/zzr_stability*.jsonl`，汇总：`results/zzr_stability_summary.json`、`results/zzr_stability_vs_short.json`、`results/zzr_stability_vs_average.json`；均为本地产物，不进 Git。
- 固定候选：`combined_short_decay`，参数和执行契约见设计文档；原 `combined` 默认保留。已完成本轮开发训练与敏感性，当前没有待续跑的批次。
- 用户的 `docs/course-requirements.md` 中期要求修改保持原样、未纳入本轮提交；旧 HAPT 分支、历史日志和暂存草稿均保留。不要清掉这些本地内容。

## 未解决问题

- 主条件开发收益得到扩种支持，但 seed 14 回退仍存在；补偿消融与 alpha 敏感性各只有两个开发种子。详见评测文档，不能推断所有场景都改善。
- 候选比原 combined 更频繁通信，WAN 和总通信增加；相对无退火短步数强对照，计算/通信账单完全相同。真实多机系统和其他模型的效果未验证。
- 本轮只评分 `val`，未运行 Fashion-MNIST test 或测试种子 101–103。独立验收尚需登记并核实团队的数据使用历史。
- HAPT 与 Fashion-MNIST 的任务、模型和主指标不同；中期仍应覆盖历史 HAPT 准备与 48 维特征，不能把两套成绩直接比较。

## 下一步

1. 保持当前候选冻结，用已保存的代码、命令和负例准备中期汇报；简洁提纲在研究文档第 4 节。
2. 按研究文档提出的独立评估方案完成登记后再做最终验收；不能把本轮扩种视为独立 test。当前不需要继续搜索同一验证集。

## 必要链接

- 长期规范：[AGENTS.md](AGENTS.md)
- 评测数字与边界：[docs/evaluation.md](docs/evaluation.md)
- 执行契约与配置：[docs/design.md](docs/design.md)
- 复现命令：[docs/reproduction.md](docs/reproduction.md)
- 研究判断、独立评估建议与中期提纲：[docs/research.md](docs/research.md)
