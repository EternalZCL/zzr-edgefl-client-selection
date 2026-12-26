# 当前交接

- 工作分支 `codex/team-integration`。课题采用 Fashion-MNIST 和 SmallCNN，比较有限回传下的云边端联邦学习。仍在验证集上迭代，等用户明确要求收尾后再冻结方法、运行正式测试。
- CPU 环境为 `.venv`，RTX 4080 Laptop GPU 环境为 `results/cuda-env`。确定性 CUDA、逐次验证、CPU 终点评分。主对照使用 4 个 PyTorch CPU 线程，单线程的 473–476 另行配对。[复现命令](docs/reproduction.md#两级低秩上传)
- 弱回传、总量宽松优先 `edge_dual_rank_k2`，快回传对比 `direct_pipeline_packed`。两条路径均每次更新访问八台次。见[同条件对照](docs/evaluation.md#两级低秩上传)和[跨带宽复核](docs/evaluation.md#新种子上的带宽复核)。
- [总量较紧](docs/evaluation.md#限额先耗尽时怎样用剩下的时间)时，`edge_dual_long` 能把空余时间用于八步训练，稳定达标率与早期得分存在取舍。新种子收益减弱，不限流量时四步更好。
- [自动选路](docs/evaluation.md#总流量与上报频率)的瓶颈是训练机会无法可靠预测收益。累计次数、时间平均和对数权重都有跨条件反例。若继续，可验证用已付费更新估计学习进度的价值，计入观测开销，对照固定路径，保持验证评分只读。
