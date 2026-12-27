# 当前交接

- `zzw` 分支处于验证阶段。[主方法与适用边界](docs/evaluation.md)已整理，静态带宽实验还不足以确定通用切换点。
- 本机 CPU 环境为 `.venv`，RTX 4080 Laptop GPU 环境为 `results/cuda-env`。主实验用确定性 CUDA 和 4 个 PyTorch CPU 线程。[复现步骤](docs/reproduction.md)
- 等用户明确开始验收，再冻结参评方法，用保留种子 301–305 做一次正式终点评测。当前不写汇报材料。
