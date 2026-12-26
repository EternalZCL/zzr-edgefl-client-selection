# 当前交接

- 工作分支 `codex/team-integration`。课题采用 Fashion-MNIST 和 SmallCNN，比较有限回传下的云边端联邦学习。仍在验证集上迭代，等用户明确要求收尾后再冻结方法、运行正式测试。
- CPU 环境为 `.venv`，RTX 4080 Laptop GPU 环境为 `results/cuda-env`。使用确定性 CUDA、逐次验证和 CPU 终点评分。复现见[带宽对照](docs/reproduction.md#复核拓扑和带宽)和[流水直连与拓扑选择](docs/reproduction.md#流水直连与拓扑选择)。
- [主对照](docs/evaluation.md#带宽和拓扑)已让直连与网关都能重叠训练与通信。弱回传优先两站缓冲，默认带宽优先版本降权流水直连。[中间带宽](docs/evaluation.md#开训前能否选对路径)下仅凭云更新次数选路不稳。
- 先看[弱回传同条件对照](docs/evaluation.md#弱回传同条件对照)和[总流量与上报频率](docs/evaluation.md#总流量与上报频率)。`adaptive_packed` 预估紧凑直连与三批网关的完整账本。单独限制总流量和额外限制 WAN 会导致不同选路。
- 尚未解决的是如何在两批和三批网关间选取合适的上报间隔。两批在弱回传下总流量更少、回传量更大。下一步可用新种子验证两批方案在中间带宽和不同数据偏斜下是否仍值得保留，比较达标时长与终点。
