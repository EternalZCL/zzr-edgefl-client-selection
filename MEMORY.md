# 当前交接

## 环境与状态

- 本地工作分支 `codex/team-integration` 已整合两条团队研究线。课程任务以 Fashion-MNIST 云边端联邦训练为主。统一评测与机制选择见[评测](docs/evaluation.md)和[研究](docs/research.md)。
- CPU 使用 `.venv`。RTX 4080 Laptop GPU 可复用 `results/cuda-env` 中的 CUDA 环境。运行命令、版本与日志合并方式见[复现说明](docs/reproduction.md)。
- CPU 主表日志为 `results/team_val.jsonl` 和 `results/team_val_k3.jsonl`。新开发种子的 [GPU 对照](docs/evaluation.md#gpu-新种子对照)已完成，日志为 `results/gpu_ablation.jsonl`，与主表和设备复核 `results/gpu_pair.jsonl` 分开。

## 待解决问题与下一步

1. 保留 `aligned_polar` 为限时主方案。下一项优先考虑在更慢的共享回传下与 `cycle_polar` 配对，检查额外通信与排班收益的[取舍](docs/research.md#当前取舍)。
2. 冻结方法和参数后，用配置中的测试种子统一验收。
3. 按[课程要求](docs/course-requirements.md)整理最终技术报告和答辩材料，保留关键消融和通信代价。
