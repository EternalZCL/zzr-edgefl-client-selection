# 当前交接

## 环境与状态

- 本地工作分支 `codex/team-integration` 已整合两条团队研究线。课程任务以 Fashion-MNIST 云边端联邦训练为主。统一评测与机制选择见[评测](docs/evaluation.md)和[研究](docs/research.md)。
- CPU 使用 `.venv`。RTX 4080 Laptop GPU 可复用 `results/cuda-env` 中的 CUDA 环境。运行命令、版本与日志合并方式见[复现说明](docs/reproduction.md)。
- CPU 主表日志为 `results/team_val.jsonl` 和 `results/team_val_k3.jsonl`。新开发种子的 [GPU 对照](docs/evaluation.md#gpu-新种子对照)已完成，日志为 `results/gpu_ablation.jsonl`，与主表和设备复核 `results/gpu_pair.jsonl` 分开。

## 待解决问题与下一步

1. 按[课程要求](docs/course-requirements.md)和[报告要回答的问题](docs/research.md#最终报告要回答的问题)先写场景、系统图、算法和验证集分析，预留正式测试表。
2. 保留 `aligned_polar` 为限时主方案。若报告需要覆盖慢回传，冻结前只补它与 `cycle_polar` 的单条件配对。确认最终方法、配置和提交后，在同一环境用测试种子统一验收。
3. 回填正式结果，核对报告与答辩图表，在独立环境按说明跑通示例。
