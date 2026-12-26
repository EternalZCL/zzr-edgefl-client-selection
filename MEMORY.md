# 当前交接

## 环境与状态

- 本地工作分支 `codex/team-integration` 已整合两条团队研究线。课程任务以 Fashion-MNIST 云边端联邦训练为主。统一评测与机制选择见[评测](docs/evaluation.md)和[研究](docs/research.md)。
- CPU 使用 `.venv`。RTX 4080 Laptop GPU 可复用 `results/cuda-env` 中的 CUDA 环境。运行命令、版本与日志合并方式见[复现说明](docs/reproduction.md)。
- CPU 主表与 GPU 开发实验分开报告。当前[逐次评分与收敛](docs/evaluation.md#平滑窗口与达标开销)用 `results/gpu_dense437.jsonl` 和 `results/gpu_smooth437.jsonl`。新配对沿用[确定性 GPU 命令](docs/reproduction.md#逐次更新与输出平滑)，比较同一组种子、预算和采样方式。

## 待解决问题与下一步

1. 用户要求继续优化，等用户明确要求收尾后再冻结方案、运行正式测试和转入交付。当前 AI Loop 只使用验证集与开发种子。
2. 对照 `edge_links_ema8`、`edge_lan4_ema8` 和 `direct_ternary_ema8`。继续检查相同总流量限制与不同 WAN 带宽下的结论，观察更新缓存能否减轻站点轮换和参与不均的影响。
