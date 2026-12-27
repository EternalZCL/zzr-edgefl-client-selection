# 当前交接

## 环境与状态

- 本地 `codex/zzr-team-refinement` 从团队整合版 `main` 的 `2403929` 开始。沿用 Fashion-MNIST、55,000 张训练图像和 180 模拟秒，以开放验证集的全局十类 Macro-F1 比较。见[评测](docs/evaluation.md)和[研究](docs/research.md)。
- 本机使用 Intel Core Ultra 5 338H 和锁定的 CPU `.venv`。团队主表和 RTX 4080 Laptop 复核来自另一台机器。[复现说明](docs/reproduction.md#zzr55)区分了各自的环境和日志。
- [最终方案](FINAL.md)按固定模拟时限下的平均 Macro-F1 选用 `polar_speed_relay`。按[离线说明](docs/reproduction.md#zzr-final)可从随仓库发布的逐种子表重算。完整日志 `results/zzr55_*.jsonl` 和单独核验的 `results/verify55_*.jsonl` 留在本地，旧 12k 记录独立保留。

## 待解决问题与下一步

1. 实验在 [α=0.3 的配对复核](docs/evaluation.md#zzr-scope)后暂停。未启动 α=1.0、跨分支训练或新的待机复跑。后续查看[整体效果图](docs/evaluation.md#overview)或[离线复核](docs/reproduction.md#离线复核整体效果)即可。
2. 新口径仍处于开发阶段。团队旧实验曾用过同一批官方测试图像。新的正式验收需要先登记独立评价方案和冻结方法，单换随机种子无法得到新的独立图像。
3. 汇报时分开讲默认网络下的同步训练与弱网下的两站缓冲。zzw 对应 [`f764aa0`](https://github.com/EternalZCL/zzr-edgefl-client-selection/tree/f764aa05dd820ab6fe52b4bde0040719b1a559b0)，只做了离线复核，未合并。两边改动涉及相同的训练、量化和分析文件。
