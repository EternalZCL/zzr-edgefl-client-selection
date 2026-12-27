# 当前交接

- 工作分支 `zzw`。研究主线与验证证据已整理，仍处于验证阶段。按用户要求暂不写汇报材料，未冻结方法或启动正式测试。
- 主方法 `edge_dual_ema16`，用 `direct_pipeline_ema16` 和 `edge_dual_sync` 比较拓扑与更新时机，保留 `direct_rotation4` 检验高吞吐直连。[验证结论与边界](docs/evaluation.md) · [方法配置](docs/design.md#课程实验入口)
- 从仓库根目录用 `python scripts/course.py` 离线复核。训练可用 CPU 环境 `.venv` 或 RTX 4080 Laptop GPU 环境 `results/cuda-env`。主线采用确定性 CUDA、四个 PyTorch CPU 线程和逐次验证。[复现](docs/reproduction.md#课程主线)
- 当前证据限于静态仿真。总量限制和较快回传各比较四个开发种子，无法确定通用的切换带宽。待明确进入验收阶段，再锁定参评组合并用保留种子 301–305 做一次正式终点评测。
