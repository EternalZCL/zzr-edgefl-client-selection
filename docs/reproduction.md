# 环境与复现

在仓库根目录使用 PowerShell。先读[评测口径](design.md)和[当前结果](evaluation.md)。日志、数据、环境和大文件均留在本机。以下开发命令只评分 `val`。

## CPU 环境

本轮运行于 Windows 11、Intel Core i9-14900HX（24 核、32 线程）、32 GiB 内存，使用已有的 `.venv`，Python 3.12.11、PyTorch 2.15.0+cpu、NumPy 2.5.5。单个训练进程最多使用 4 个 PyTorch CPU 线程，首批团队主表使用 4 个进程，补充实验另用 2 个进程。新机器用项目锁文件安装。

```powershell
uv sync --locked --default-index https://mirrors.aliyun.com/pypi/simple/
$python = ".venv/Scripts/python.exe"
& $python -m unittest discover -s tests -v
```

## 团队主表

```powershell
& $python scripts/pathfind.py --jobs 4
& $python scripts/check_schedule.py
```

第一条命令按[固定方法列表](../scripts/pathfind.py)和 [YAML](../configs/default.yaml) 中的开发种子运行。首次使用会下载数据到 `data/fashion_mnist/`。进程数只影响实耗和机器负载。默认日志为 `results/team_val.jsonl`，每次完成一条即写盘。结果摘要为 `results/team_val_summary.json`，含逐种子分数、九个配对比较和方向变换与尾段平均的交互差值。第二条命令从融合方法的日志重放抽样、通信、训练步数、平均窗口及末尾未同步的费用。

本机首批运行了 17 种方法，看到同步间隔的通信代价后，追加了三批方案移植方向拉齐的对照。当前默认方法表含这 18 项，一次运行即可重现全部条件。已有日志时可直接重算，不必重新训练。要整批重跑，用 `--output results/team_repeat.jsonl` 指定新文件，复核时相应使用 `--pattern team_repeat.jsonl`。研究入口运行前检查实验代码和配置已提交，记录 Git 提交、环境、命令、完整配置和方法选项，拒绝覆盖已有日志。

```powershell
& $python scripts/pathfind.py --summarize results/team_val.jsonl results/team_val_k3.jsonl
& $python scripts/check_schedule.py --pattern "team_val*.jsonl"
& $python scripts/plot_team.py
& $python scripts/summarize_study.py --baseline aligned_polar --candidate aligned_polar_tailavg --alpha 0.1 --seeds 1,2,3,4
```

上述命令适用于本机分批日志。一次运行完整的 18 种方法后，第一条命令仅传入该次生成的一个文件，账本回放也指定同一文件。

## 单独复跑与扩展研究

```powershell
& $python scripts/run.py --method aligned_polar --seeds 1 --split val --no-log
& $python scripts/dev_study.py --phase scope03 --methods compact_aligned aligned_polar --seeds 5,6 --alpha 0.3 --jobs 2
& $python scripts/check_schedule.py --pattern scope03.jsonl
& $python scripts/summarize_study.py --pattern scope03.jsonl --baseline compact_aligned --candidate aligned_polar --seeds 5,6 --alpha 0.3 --output results/scope03_pairs.json
```

`run.py` 默认追加到 `results/experiments.jsonl`，可用 `--budget` 改模拟秒数。开发研究用 `dev_study.py`，它附加逐轮诊断，仅开放验证集。两条入口从同一份[方法表](../tracks/__init__.py)取参。`--help` 列出所有方法。上面的扩展示例是复现用命令，不代表已取得对应结果。

## 可选 CUDA 环境

本机已用 uv 缓存建立独立环境 `results/cuda-env`，使用 RTX 4080 Laptop GPU（12 GiB）、Python 3.13.7、PyTorch 2.13.0+cu130、NumPy 2.5.5 和 scikit-learn 1.9.0。保留原 CPU 锁文件。已有环境直接使用 `$gpu`，本机离线重建用下列命令。

```powershell
$gpu = "results/cuda-env/Scripts/python.exe"
uv venv --python 3.13 results/cuda-env
uv pip install --offline --index-strategy unsafe-best-match --python $gpu --index https://download.pytorch.org/whl/cu130 --default-index https://mirrors.aliyun.com/pypi/simple/ "torch==2.13.0+cu130" "numpy==2.5.5" "scikit-learn==1.9.0" "pyyaml==6.0.5"
```

```powershell
& $gpu scripts/run.py --device cuda --method aligned_polar --seeds 1 --no-log
& $gpu scripts/dev_study.py --device cuda --phase gpu_pair --methods compact_aligned aligned_polar --seeds 1 --jobs 1
& $gpu scripts/check_schedule.py --pattern gpu_pair.jsonl
```

以上安装命令复用本机缓存。没有缓存的机器需联机安装对应依赖。绘图使用原 CPU 环境中的 Matplotlib。

运行整套 GPU 主表可用 `& $gpu scripts/pathfind.py --device cuda --jobs 1 --output results/team_cuda.jsonl`。CUDA 环境直接调用其解释器，以免 `uv run` 自动同步为项目的 CPU 依赖。使用同一解释器分别指定 `--device cpu` 和 `--device cuda` 可隔离设备影响。先做短预算预热，再比较同方法、同种子、同预算的实耗。对比批量吞吐还应固定任务清单并计入进程启动和并发负载。

CUDA Graph 用于多次重复的本地 SGD，要求每端至少有一个完整 batch，默认条件为最少 40 张、batch 32。云端与边缘聚合、通信编解码和评测仍在 CPU。设备变化可能改变浮点舍入及后续优化路径，跨设备分数分表报告。

## 测试与历史复现

开发种子默认为 1–4，可增加新的开发种子。101–103、201–205 已用于旧协议测试，301–305 留给新协议。冻结方法后通过 `run.py --split test` 对每个入选方法运行同一组测试种子，不指定 `--seeds` 时自动使用配置中的测试组。测试入口只评价最终模型。

12k 历史结果保留原来的两套运行环境、脚本和参数，按[云端方向与调度分支](https://github.com/EternalZCL/zzr-edgefl-client-selection/blob/a5a55ce/docs/reproduction.md)和[低精度传输与尾段平均分支](https://github.com/EternalZCL/zzr-edgefl-client-selection/blob/3d0e10d/docs/reproduction.md)对应的提交复现。新框架变更了消息计费和 FP16 广播起点，仅改回训练样本数不能复原旧实验。
