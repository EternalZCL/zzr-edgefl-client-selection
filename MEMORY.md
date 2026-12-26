# 当前交接

## 运行与资料

- 工作分支 `codex/team-integration`。课题采用 Fashion-MNIST 和统一 SmallCNN，比较有限回传下的云边端联邦学习。先看[带宽与拓扑结果](docs/evaluation.md#带宽和拓扑)、[方法取舍](docs/research.md)和[复核命令](docs/reproduction.md#复核拓扑和带宽)。
- 本机 CPU 环境为 `.venv`，RTX 4080 Laptop GPU 环境为 `results/cuda-env`。当前配对使用确定性 CUDA、逐次验证和 CPU 终点评分。八个开发种子的原始结果是 `results/gpu_rep441.jsonl`、`results/gpu_slowrep441.jsonl` 和 `results/gpu_ready441.jsonl`。

## 当前停点

用户要求本批结束后暂停，等明确指示再启动训练。尚未冻结方法，正式测试留到用户明确要求收尾后。

- 关键未决问题是同步直连与两站缓冲的排程差异。批间流水直连已有短程核验，下一轮可优先在弱回传下与同编码的同步直连、两站缓冲配对。
- 两站秩 8 无反馈在默认带宽、种子 446 的 GPU 实验中发散。复查时定位首个异常更新，保留失败记录。三值下行紧凑封装已核验逐项解码，整程效果尚未测定。
