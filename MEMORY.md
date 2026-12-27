# 当前交接

- `zzw` 已冻结两站缓冲方案并完成正式验收。直接阅读[最终方案与实验结果](docs/evaluation.md)，静态带宽实验不足以确定通用切换点。
- 本机 CPU 环境为 `.venv`，RTX 4080 Laptop GPU 环境为 `results/cuda-env`。主实验用确定性 CUDA 和 4 个 PyTorch CPU 线程。[复现步骤](docs/reproduction.md)
- 301–305 的正式终点评测已完成。用 `python scripts/acceptance.py` 离线检查已提交的数据。后续探索使用验证集。
