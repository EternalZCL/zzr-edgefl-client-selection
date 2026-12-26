# 当前交接

## 环境与状态

- 本地工作分支 `codex/team-integration` 已整合两条团队研究线。课程任务以 Fashion-MNIST 云边端联邦训练为主。统一评测与机制选择见[评测](docs/evaluation.md)和[研究](docs/research.md)。
- CPU 使用 `.venv`。RTX 4080 Laptop GPU 可复用 `results/cuda-env` 中的 CUDA 环境。运行命令、版本与日志合并方式见[复现说明](docs/reproduction.md)。
- 主表原始数据在 `results/team_val.jsonl` 和 `results/team_val_k3.jsonl`，汇总为 `results/team_val_summary.json`。设备复核 `results/gpu_pair.jsonl` 单列，不混入主表。

## 待解决问题与下一步

1. 以 `aligned_polar` 为质量候选，`lan16_polar_tailavg` 为低 WAN 候选。用同一 CUDA 环境重跑对应基线与候选，在新开发种子上检查稳定性和带宽、异构程度变化下的取舍。
2. 新口径尚未评价官方测试集。确认方法与参数后冻结，再用配置中的测试种子执行一次统一验收。说明团队旧实验曾用过同一批官方测试图像。
3. 按[课程要求](docs/course-requirements.md)整理最终技术报告和答辩材料，保留关键消融和通信代价。
