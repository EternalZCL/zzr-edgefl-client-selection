# 当前交接

## 环境与状态

- 本地工作分支 `codex/team-integration` 已整合两条团队研究线。课程任务以 Fashion-MNIST 云边端联邦训练为主。统一评测与机制选择见[评测](docs/evaluation.md)和[研究](docs/research.md)。
- CPU 使用 `.venv`。RTX 4080 Laptop GPU 可复用 `results/cuda-env` 中的 CUDA 环境。运行命令、版本与日志合并方式见[复现说明](docs/reproduction.md)。
- CPU 主表与 GPU 开发实验分开报告。[同步与异步对照](docs/evaluation.md#同步与异步对照)的主要日志为 `results/gpu_buffer_check.jsonl`、`results/gpu_buffer_switch.jsonl`。新配对建议用同一环境和 `--device cuda --deterministic`。

## 待解决问题与下一步

1. 用户要求继续优化，等用户明确要求收尾后再冻结方案、运行正式测试和转入交付。当前 AI Loop 只使用验证集与开发种子。
2. `edge_buffer4` 同步达标早，`edge_buffer2_decay` 缓冲异步终点较高但多通信。下轮优先用等报告数或等字节预算区分更新时机和额外训练的作用，检查快站参与偏差。弱回传的同步对照见[评测](docs/evaluation.md#共享回传受限时的表现)。
