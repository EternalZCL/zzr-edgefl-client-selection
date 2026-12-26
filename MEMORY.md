# 当前交接

## 环境与状态

- 本地工作分支 `codex/team-integration` 已整合两条团队研究线。课程任务以 Fashion-MNIST 云边端联邦训练为主。统一评测与机制选择见[评测](docs/evaluation.md)和[研究](docs/research.md)。
- CPU 使用 `.venv`。RTX 4080 Laptop GPU 可复用 `results/cuda-env` 中的 CUDA 环境。运行命令、版本与日志合并方式见[复现说明](docs/reproduction.md)。
- CPU 主表与 GPU 开发实验分开报告。[同步与异步对照](docs/evaluation.md#同步与异步对照)的限时日志见 `results/gpu_buffer_check.jsonl` 和 `results/gpu_timed_ema.jsonl`，固定工作量见 `results/gpu_equal*.jsonl` 和 `results/gpu_weak392.jsonl`。新配对建议用同一环境和 `--device cuda --deterministic`。

## 待解决问题与下一步

1. 用户要求继续优化，等用户明确要求收尾后再冻结方案、运行正式测试和转入交付。当前 AI Loop 只使用验证集与开发种子。
2. 当前优先比较 `edge_buffer2_ema` 和 `edge_buffer4_ema`，按[固定训练步数与通信量](docs/evaluation.md#固定训练步数与通信量)核对收敛和终点。下一步检查降低数据异质性后两站缓冲的收益是否保持，关注少数种子的回退与站点参与偏差。
