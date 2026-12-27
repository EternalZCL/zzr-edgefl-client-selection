# 云边端协同联邦学习

本项目用 Fashion-MNIST 模拟四家门店的 24 台终端协同训练服饰分类器。每店网关先合并本地更新，云端凑齐两站就更新并回复，让先完成的站点尽早继续训练。

**[最终方案与实验结果](docs/evaluation.md)** 解释弱回传时两站缓冲如何减少等待、提高限时得分，以及为什么回传提速或限制总流量后流水直连更有优势。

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
