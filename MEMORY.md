# 当前交接

## 环境与状态

- 本地 `codex/zzr-team-refinement` 从团队整合版 `main` 的 `2403929` 开始。沿用 Fashion-MNIST、55,000 张训练图像和 180 模拟秒，以开放验证集的全局十类 Macro-F1 比较。见[评测](docs/evaluation.md)和[研究](docs/research.md)。
- 本机使用 Intel Core Ultra 5 338H 和锁定的 CPU `.venv`。团队主表和 RTX 4080 Laptop 复核来自另一台机器。[复现说明](docs/reproduction.md#zzr55)区分了各自的环境和日志。
- 本机续研原始行在 `results/zzr55_*.jsonl`。单独复跑的 `results/verify55_*.jsonl` 只用于核验，不重复计数。原始数据保存在本地，Git 中保留实现、命令和汇总。旧 12k 记录独立保留。

## 待解决问题与下一步

1. 以整合版 `aligned_polar` 为团队对照。优先比较[端边双向压缩并补发误差和只转发下行](docs/evaluation.md#zzr-cost)的取舍。下一步用相同种子改变类别偏斜程度，检查质量与排班收益的适用条件。
2. 新口径仍处于开发阶段。团队旧实验曾用过同一批官方测试图像。新的正式验收需要先登记独立评价方案和冻结方法，单换随机种子无法得到新的独立图像。
3. 按[课程要求](docs/course-requirements.md)整理最终技术报告和答辩材料，保留关键消融和通信代价。
