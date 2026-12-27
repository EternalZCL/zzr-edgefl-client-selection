# 云边端协同联邦学习

共享回传带宽有限时，网关先聚合能让分类模型更早稳定可用吗？本项目用 Fashion-MNIST 模拟 24 台终端、4 个站点和 1 台云服务器，比较终端直连、四站同步和两站缓冲的训练效果与通信成本。

**[最终方案与实验结果](docs/evaluation.md)** 包含方法思路、正式测试、收敛曲线、消融和适用边界。

在仓库根目录运行以下命令，用 Python 标准库重算[正式测试](docs/test.csv)和[开发验证](docs/validation.csv)均值，无需下载数据或训练。

```powershell
python scripts/acceptance.py
python scripts/course.py
```

| 想了解什么 | 入口 |
| --- | --- |
| 如何用 CPU 或 GPU 重跑 | [环境与复现](docs/reproduction.md) · [验证入口](scripts/course.py) · [验收入口](scripts/acceptance.py) |
| 数据怎么划分，更新如何聚合，流量怎么算 | [实现与计费](docs/design.md) · [方法配置](tracks/__init__.py) |
| 为什么做这些对照 | [研究思路与相关工作](docs/research.md) · [课程原文](docs/course-requirements.md) |

[当前交接](MEMORY.md) · [协作规范](AGENTS.md)
