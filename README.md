# 云边端协同联邦学习

用 Fashion-MNIST 在 24 台终端、4 个站点和一台云服务器上模拟协同训练。核心问题是共享回传带宽有限时，网关先聚合能否让分类模型更早稳定可用，以及代价由哪一段链路承担。

## 开始复核

在仓库根目录运行以下命令。默认只用 Python 标准库读取[逐种子验证数据](docs/validation.csv)，不会下载数据或启动训练。

```powershell
python scripts/course.py
```

- [主线与验证边界](docs/evaluation.md)给出限时、等训练量、总流量受限和较快回传四组对照。
- [从头运行](docs/reproduction.md#课程主线)可选 CPU 或 GPU。课程入口只用验证集。
- [研究问题](docs/research.md) · [执行与计费规则](docs/design.md) · [课程要求](docs/course-requirements.md)
- [当前交接](MEMORY.md) · [协作规范](AGENTS.md)

## 代码入口

[课程实验](scripts/course.py)选取[方法表](tracks/__init__.py)中的主方法、对照与两项消融。网关训练在 [combined.py](tracks/combined.py)，分站时钟和回传排队在 [edge_events.py](tracks/edge_events.py)，流水直连在 [direct.py](tracks/direct.py)。各路径共用[评测运行器](core/runner.py)、[通信账本](core/network.py)与[默认配置](configs/default.yaml)。

单独运行任意已有方法用 [run.py](scripts/run.py)，扩展对照用 [dev_study.py](scripts/dev_study.py)。
