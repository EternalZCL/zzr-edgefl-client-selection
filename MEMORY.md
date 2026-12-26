# 当前交接

## 环境与状态

- 本地工作分支 `codex/team-integration` 已整合两条团队研究线。课程任务以 Fashion-MNIST 云边端联邦训练为主。统一评测与机制选择见[评测](docs/evaluation.md)和[研究](docs/research.md)。
- CPU 使用 `.venv`。RTX 4080 Laptop GPU 可复用 `results/cuda-env` 中的 CUDA 环境。运行命令、版本与日志合并方式见[复现说明](docs/reproduction.md)。
- CPU 主表日志为 `results/team_val.jsonl` 和 `results/team_val_k3.jsonl`。新开发种子的 [GPU 对照](docs/evaluation.md#gpu-新种子对照)已完成，日志为 `results/gpu_ablation.jsonl`，与主表和设备复核 `results/gpu_pair.jsonl` 分开。

## 待解决问题与下一步

1. 用户要求继续优化，等用户明确要求收尾后再冻结方案、运行正式测试和转入交付。当前 AI Loop 只使用验证集与开发种子。
2. 以 `aligned_polar` 为限时参照，优先检验边云稀疏上行的索引和数值编码能否降低通信成本，保留 `cycle_polar` 作为不同排班的对照。
