# 环境与复现

## 离线复核

在仓库根目录用 Python 3.10 或更新版本运行 `python scripts/course.py`。程序只用标准库检查[逐种子数据](validation.csv)中的方法与种子组合，重算四组均值。`stable` 显示稳达次数，`at/s` 只平均达标者的时刻。[指标定义](design.md#指标)

CSV 有 120 条验证记录，不含原始样本、模型或曲线。只查[验证结果](evaluation.md)可到此为止。复核具体更新和字节账单需重训生成 JSONL。

## 训练环境

以下命令适用于仓库根目录的 PowerShell。首次训练会下载 Fashion-MNIST 训练文件至 `data/fashion_mnist/`。训练依赖见 [pyproject.toml](../pyproject.toml)，锁文件使用 CPU 版 PyTorch。

**CPU**　已有 `.venv` 可以直接使用。新环境先执行 `uv sync --locked`。本机为 Windows 11、i9-14900HX、32 GiB 内存，CPU 环境使用 Python 3.12.11 和 PyTorch 2.15.0+cpu。

```powershell
$cpu = ".venv/Scripts/python.exe"
& $cpu -m unittest discover -s tests
& $cpu scripts/course.py --run work --one-seed
```

**可选 GPU**　已有 CUDA 版 PyTorch 时，只需把 `$gpu` 指向对应的解释器。主实验用 RTX 4080 Laptop GPU（12 GiB）、Python 3.13.7、PyTorch 2.13.0+cu130、NumPy 2.5.5。新建独立环境时执行以下两行。

```powershell
uv venv --python 3.13 results/cuda-env
uv pip install --python results/cuda-env/Scripts/python.exe --torch-backend cu130 "torch==2.13.0+cu130" "numpy==2.5.5" "scikit-learn==1.9.0" "pyyaml==6.0.5"
```

```powershell
$gpu = "results/cuda-env/Scripts/python.exe"
& $gpu -c "import torch; print(torch.__version__, torch.cuda.get_device_name())"
& $gpu scripts/course.py --run all --device cuda
```

课程入口开启确定性计算，主实验使用 4 个 PyTorch CPU 线程。CUDA 加速本地训练和中间评分，终点评测与聚合在 CPU 上完成。更换设备、PyTorch 版本或线程数可能改变分数，比较前核对日志 `environment`。[实测差异](evaluation.md#设备与复现)

## 四组实验

[课程入口](../scripts/course.py)只训练 `val`。省略 `--device` 时用 CPU。`--run all` 顺序执行四组，换成表中名称可单独重跑，加 `--one-seed` 只跑 457。

| `--run` | 对照 | 开发种子 | 运行数 |
| --- | --- | --- | ---: |
| `weak` | 1/2 Mbps，180 秒，基线与[两项消融](evaluation.md#两项消融) | 457–464 | 80 |
| `work` | 同带宽，三种方案各完成 1,728 台次 | 457–464 | 24 |
| `cap` | 1/2 Mbps，LAN 与 WAN 合计 32 MiB | 457–460 | 8 |
| `fast` | 5/10 Mbps，不限流量 | 457–460 | 8 |

默认目录为 `results/course/<组名>`，单种子目录加 `_457`。每组生成同名 JSONL，汇总 CSV 以 `--run` 的值命名。程序不覆盖已有日志，重跑可用 `--outdir` 指定新目录。`--run all` 完成后，可用下列命令比对数据、回放排班、计算配对区间和重绘两张主图。

```powershell
git diff --no-index docs/validation.csv results/course/all/all.csv
foreach ($case in "weak", "work", "cap", "fast") {
    & $cpu scripts/check_schedule.py --pattern "course/all/$case.jsonl"
}
& $cpu scripts/summarize_study.py --pattern course/all/weak.jsonl --baseline edge_dual_sync --candidate edge_dual_ema16 --output results/sync_pairs.json
& $cpu scripts/plot_course.py --input results/course/all --outdir results/figures
```

`--pattern` 相对于 `results/`，回放只处理带训练轨迹的方法。配对时一次只选相同条件、相同种子的一组日志。绘图读取 `weak.jsonl` 和 `work.jsonl`，需完整八个种子和 Matplotlib。

## 补充对照

[单方法入口](../scripts/run.py)用于快速检查，默认配置的 WAN 是 5/10 Mbps。[批量入口](../scripts/dev_study.py)固定使用验证集，每次用不同的 `--phase` 将轨迹写入 `results/<phase>.jsonl`。以下示例使用上面定义的解释器。

```powershell
& $cpu scripts/run.py --method edge_dual_ema16 --seeds 457 --wan-mbps 1 2 --budget 6 --no-log

$study = @("scripts/dev_study.py", "--device", "cuda", "--deterministic", "--every-update", "--cuda-curve")
$pair = @("direct_pipeline_packed", "edge_dual_rank_k2")
& $gpu @study --phase partition_size --wan-mbps 1 2 --seeds "457,458,459,460" --methods @pair --partition quantity
& $gpu @study --phase route_cap --wan-mbps 1 2 --seeds "457,458,459,460,461,462,463,464" --methods @pair --total-mib 32
& $cpu scripts/assess_topology.py --policy adaptive_dual results/route_cap.jsonl
```

`$pair` 为 64 台次预测窗口的流水直连与两站缓冲。下表给出[补充实验](evaluation.md#补充实验)需要替换的参数。未列项遵循[配置](../configs/default.yaml)。CPU 重跑时从 `$study` 去掉 `--device cuda` 和 `--cuda-curve`，改用 `$cpu`。

| 要复核的差异 | 方法与参数 |
| --- | --- |
| 数据与重复访问 | 457–460、1/2 Mbps。`$pair` 分别用默认划分、`--partition quantity` 和 `--partition iid`。去重另用 457–464，对比 `edge_dual_rank_k2` 和 `edge_distinct`。 |
| 固定传输时间 | 457–460，`edge_packed_k2` 用 `--wan-mbps 1 2`，`edge_dual_rank_k2` 将上行改为 `0.733865053171984`，即两种上行包长比 8005/10908。测重建误差用 [profile_uploads.py](../scripts/profile_uploads.py)。 |
| 缓冲大小和本地先验 | 429–432、5/10 Mbps，`--reports 480`，去掉逐次评分两项开关。比较 `edge_buffer4_ema`、`edge_buffer2_ema`、`edge_async_ema`、`edge_buffer2_half_ema`、`edge_prior_sqrt`、`edge_prior`。 |
| 就绪即传 | 437–440 或 441–448、1/2 Mbps，`edge_rank8_ef` 对 `edge_eager_rank8`。 |
| 预算与选路 | 457–464、1/2 Mbps，`$pair` 分别不限量、限总量 32 MiB、再加 `--wan-mib 12` 或 `26`。另用 477–480、1.5/3 Mbps 和 481–484、2/4 Mbps，仅限总量 32 MiB，以 `--policy adaptive_service` 复核时间加权选择。 |
| 延长训练 | 457–464、469–472，1/2 Mbps、`--total-mib 32`。比较 `edge_dual_rank_k2`、`edge_dual_long`、`edge_dual_idle`。不限量只比较前两种，457–460。 |
| 线程与带宽 | 独立 PowerShell 窗口设 `$env:OMP_NUM_THREADS = "1"` 和 `$env:MKL_NUM_THREADS = "1"`。473–476 用 `$pair` 比较 1/2 和 5/10 Mbps。弱回传另跑 `edge_dual_ema16` 复核平滑。461 的线程对照用 1/2 Mbps、总量 32 MiB。 |

团队的 CPU 组合筛选单独使用种子 1–4。以下命令训练 18 种方法并绘制配对差异图。

```powershell
& $cpu scripts/pathfind.py --jobs 4 --output results/team_cpu.jsonl
& $cpu scripts/plot_team.py --input results/team_cpu_summary.json --output results/figures/team-combinations.png
```

## 正式验收

课程入口和批量开发入口只使用 `val`。方法冻结后，单方法入口的 `--split test` 默认使用保留种子 301–305，只评价最终模型。
