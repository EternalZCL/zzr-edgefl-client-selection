# 当前工作记忆 (`MEMORY.md`)

> 仅保留当前环境、未解决问题、下一步与必要链接；阶段推进后原位替换，不累加历史时间线或长结果表。

## 当前环境

- 运行时：`uv` + Python `>=3.10,<3.14` + PyTorch CPU 版（训练默认固定 4 CPU 线程；核心模拟预算与评测分数不依赖本机算力）
- 数据集：Fashion-MNIST 自动缓存于 `data/fashion_mnist/`（不进 Git）

## 未解决问题

- 起步融合版 `combined` 在 `alpha=0.1` 两个开发种子间波动偏大（详见 [docs/evaluation.md](docs/evaluation.md)），需排查动量与稀疏压缩叠加引起的稳定性问题。
- `track_a_hierfl` / `combined` 的端-边局域网总流量较高，需评估分层同步周期与异构慢节点步数策略。
- `alpha=0.3 / 1.0` 敏感性实验与冻结后的 `test` 集验收（`seeds=101,102,103`）尚未执行。

## 下一步

1. 推送当前干净底座与探路结论到远端 `main`。
2. 并行推进 `tracks/` 下三条机制赛道（分层聚合、通信压缩、抗漂移优化），收束后合入 `tracks/combined.py` 做消融与多 `alpha` 验证。

## 必要链接

- 长期规范：[AGENTS.md](AGENTS.md)
- 评测数字与边界：[docs/evaluation.md](docs/evaluation.md)
- 执行契约与配置：[docs/design.md](docs/design.md)
- 复现命令：[docs/reproduction.md](docs/reproduction.md)
- 研究判断与方向：[docs/research.md](docs/research.md)
