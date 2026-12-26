# 当前交接

- 工作分支 `codex/team-integration`。课题采用 Fashion-MNIST 和 SmallCNN，比较有限回传下的云边端联邦学习。仍在验证集上迭代，等用户明确要求收尾后再冻结方法、运行正式测试。
- CPU 环境为 `.venv`，RTX 4080 Laptop GPU 环境为 `results/cuda-env`。使用确定性 CUDA、逐次验证和 CPU 终点评分。复现见[带宽对照](docs/reproduction.md#复核拓扑和带宽)和[流水直连与拓扑选择](docs/reproduction.md#流水直连与拓扑选择)。
- [主对照](docs/evaluation.md#带宽和拓扑)已让直连与网关都能重叠训练与通信。弱回传优先两站缓冲，默认带宽优先版本降权流水直连。[中间带宽](docs/evaluation.md#开训前能否选对路径)下仅凭云更新次数选路不稳。
- [双重预算](docs/evaluation.md#相同时间和回传流量上限)下，回传限额可改变终点排序。弱回传下[紧凑封装](docs/evaluation.md#弱回传下缩短报文还是减少训练)稳定节流，保留每端四步。当前 `adaptive` 仍预测双位图方案。
- 下一步优先查清网关的局域网流量代价能否降低。可先在相同时间、WAN 和总流量限制下用排程筛选端边传输方式，再用新开发种子复核候选。
