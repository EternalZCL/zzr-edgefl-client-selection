# 云边端协同联邦学习

在模拟的多站点服饰图像分类任务中，24 个终端通过 4 个边缘节点与云端协作。研究在终端速度与数据分布各异时，什么时候由站点先聚合更划算，什么时候让终端直接连云。比较相同训练时限内的分类质量、达标时长和两级网络流量。

实验采用 Fashion-MNIST 和统一的 SmallCNN。共享训练池、验证集和计费规则，比较经典联邦基线、分层聚合、通信压缩、设备排班及云端优化。

## 从哪里开始

- **了解小组成果**　先看[验证集结论与对照图](docs/evaluation.md)，再看[为什么选这些组合](docs/research.md)和[课程要求](docs/course-requirements.md)。
- **运行实验**　默认用 [CPU](docs/reproduction.md#cpu)，可选 [GPU 加速](docs/reproduction.md#gpu)（`--device cuda`）。从[限时与等训练量对照](docs/reproduction.md#限时与等训练量对照)开始，或运行[带流量上限的自动选择](docs/reproduction.md#总流量与上报频率)。已有日志可[复核 CPU 主表](docs/reproduction.md#replay)。
- **接手开发**　查阅[当前进度与下一步](MEMORY.md)、[数据划分与通信记账](docs/design.md)和[协作规范](AGENTS.md)。

## 代码入口

[默认配置](configs/default.yaml)定义共享条件。[运行器](core/runner.py)负责训练和评分，[网络账本](core/network.py)约束模拟开销。[基线](baselines/)与[组合方法](tracks/__init__.py)通过同一入口运行。[基础组合](scripts/pathfind.py)和[机制对照](scripts/dev_study.py)共用方法表，支持从原始日志[重算配对差异](scripts/summarize_study.py)。
