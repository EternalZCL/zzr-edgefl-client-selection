# 云边端协同联邦学习

在模拟的多站点服饰图像分类任务中，24 个终端通过 4 个边缘节点与云端协作。研究目标是在终端速度、类别分布和两级带宽各不相同的情况下，提高固定时间预算内的分类质量，并量化通信代价。

实验采用 Fashion-MNIST 和统一的 SmallCNN。共享训练池、验证集和计费规则，比较经典联邦基线、分层聚合、通信压缩、设备排班及云端优化。CPU 与 CUDA 可分别运行。

## 从哪里开始

- [课程要求](docs/course-requirements.md) · [团队研究问题和取舍](docs/research.md)
- [评测结果与适用范围](docs/evaluation.md) · [数据、算法与通信记账](docs/design.md)
- [配置环境、运行组合实验和复核结果](docs/reproduction.md)
- [下一步](MEMORY.md) · [协作规范](AGENTS.md)

## 代码入口

[默认配置](configs/default.yaml)定义共享条件。[运行器](core/runner.py)负责训练和评分，[网络账本](core/network.py)约束模拟开销。[基线](baselines/)与[组合方法](tracks/__init__.py)通过同一入口运行。[团队实验](scripts/pathfind.py)定义需要比较的组合，支持从原始日志重算配对差异。
