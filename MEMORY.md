# 当前交接

## 环境与状态

- 本地工作分支 `codex/team-integration` 已整合两条团队研究线。课程任务以 Fashion-MNIST 云边端联邦训练为主。统一评测与机制选择见[评测](docs/evaluation.md)和[研究](docs/research.md)。
- CPU 使用 `.venv`。RTX 4080 Laptop GPU 可复用 `results/cuda-env` 中的 CUDA 环境。运行命令、版本与日志合并方式见[复现说明](docs/reproduction.md)。
- CPU 主表与 GPU 开发实验分开报告。当前[两级压缩对照](docs/evaluation.md#两级上行压缩)日志为 `results/gpu_bitmap*.jsonl` 和 `results/gpu_repeatable.jsonl`。新配对建议用同一环境和 `--device cuda --deterministic`，与默认 CUDA 结果分组。

## 待解决问题与下一步

1. 用户要求继续优化，等用户明确要求收尾后再冻结方案、运行正式测试和转入交付。当前 AI Loop 只使用验证集与开发种子。
2. 保留 `aligned_polar` 为参照，`aligned_polar_bitmap8_lan50` 为两级节流候选。下轮优先区分额外训练步数与终端编解码的实耗，寻找能保留通信收益的低开销实现。
