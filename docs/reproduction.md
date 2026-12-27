# 环境与复现

[课程主线](#课程主线)可用标准库从仓库中的逐种子指标重算结果。重训时在仓库根目录打开 PowerShell，选择 CPU 或 GPU。原始数据、训练环境和完整日志不随 Git 分发。

## CPU

默认使用 CPU。本机已有 `.venv`，新机器先执行 `uv sync --locked --default-index https://mirrors.aliyun.com/pypi/simple/`。

```powershell
$cpu = ".venv/Scripts/python.exe"
& $cpu scripts/run.py --method aligned_polar --seeds 1 --budget 12 --no-log
```

首次训练自动下载 Fashion-MNIST 训练文件至 `data/fashion_mnist/`。以上命令用 12 模拟秒检查流程，只在验证集评分，不写日志。去掉 `--budget 12` 即使用[默认配置](../configs/default.yaml)的完整预算。单元测试用 `& $cpu -m unittest discover -s tests -v`。

CPU 主表环境为 Windows 11、i9-14900HX（24 核、32 线程）、32 GiB、Python 3.12.11、PyTorch 2.15.0+cpu、NumPy 2.5.5。每个进程最多 4 个 PyTorch CPU 线程，首批 4 个进程，补充实验 2 个进程。

## GPU

**可选加速**　单次运行、配对对照和整组实验都支持 `--device cuda`。本机可复用 `results/cuda-env`，也可将 `$gpu` 指向其他已装好依赖的 CUDA 版 PyTorch 解释器。用同一解释器改传 `--device cpu` 可对照设备差异。

<details>
<summary>尚无可用环境时，按本机版本新建独立 CUDA 环境</summary>

```powershell
uv venv --python 3.13 results/cuda-env
uv pip install --python results/cuda-env/Scripts/python.exe --torch-backend cu130 --default-index https://mirrors.aliyun.com/pypi/simple/ "torch==2.13.0+cu130" "numpy==2.5.5" "scikit-learn==1.9.0" "pyyaml==6.0.5"
```

本机使用 uv 0.12.5、Python 3.13.7 和 RTX 4080 Laptop GPU（12 GiB）。缓存完整时可给安装命令加 `--offline`。项目锁文件指定 CPU 版 PyTorch，因此直接调用独立解释器运行 CUDA。

</details>

```powershell
$gpu = "results/cuda-env/Scripts/python.exe"
& $gpu -c "import torch; print(torch.__version__, torch.cuda.get_device_name())"
& $gpu scripts/run.py --device cuda --method aligned_polar --seeds 1 --budget 12 --no-log
```

GPU 加速本地训练，聚合、编解码和终点评测仍用 CPU。中间评分默认在 CPU 上进行，开发实验可用 `--cuda-curve`。CUDA Graph 要求每端至少有一个完整 batch，默认最少 40 张、batch 32。模拟预算和通信计费规则不变，浮点差异可能影响分数。正式对照在同一设备和环境下运行，[跨设备实测](evaluation.md#设备和复现检查)单独报告。测速先预热，再固定方法、种子和预算，批量测速另计启动开销和并发负载。

单次、配对和整组训练都可加 `--deterministic` 开启 PyTorch 严格确定性检查。当前 GPU 环境下，默认自适应池化的反向计算可能产生微小差异。严格模式在 GPU 上使用[相同池化区域](design.md#可选的确定性计算)的固定窗口实现。同一对照组使用同一开关，旧日志未设置时保持默认行为。

主对照沿用 4 个 PyTorch CPU 线程。实验日志以 `environment.threads` 记录实际线程数，配对工具核对两端环境。[线程数和带宽复核](#两级低秩上传)另用单线程。

## 课程主线

在仓库根目录用 Python 3.10 或更新版本执行 `python scripts/course.py` 即可离线复核[主对照](evaluation.md#限时与等训练量对照)。只读 [validation.csv](validation.csv) 中的逐种子指标，用标准库核对每组方法和种子后重算均值。该数据表不含训练样本、模型、完整轨迹或测试分数。要独立核验轨迹，使用下方训练入口。

| `--run` | 主要比较 | 种子 | 运行数 |
| --- | --- | --- | ---: |
| `weak` | 1/2 Mbps，经典基线、两条直连、两个网关及两项消融 | 457–464 | 80 |
| `work` | 同样的回传速率，固定 1,728 台次，三条路径 | 457–464 | 24 |
| `cap` | 1/2 Mbps，总量上限 32 MiB，流水直连与两站缓冲 | 457–460 | 8 |
| `fast` | 5/10 Mbps，不限流量，同两条路径 | 457–460 | 8 |

训练入口固定为 `val`，共用[默认配置](../configs/default.yaml)、确定性计算和逐次更新评分。默认 CPU，GPU 需使用前述 CUDA 环境。以下两条命令分别验证单个种子的等量流程和重跑全部四组，按需选用。

```powershell
& .venv/Scripts/python.exe scripts/course.py --run work --one-seed
& results/cuda-env/Scripts/python.exe scripts/course.py --run all --device cuda
```

`--one-seed` 只运行 457。默认结果目录为 `results/course/<组名>`，单种子目录带 `_457`。每组保留 JSONL，逐种子指标写到同目录的 CSV，不会覆盖仓库内的验证数据。再次运行同组可用 `--outdir` 指定新目录。重跑全部四组后，用 `git diff --no-index docs/validation.csv results/course/all/all.csv` 可以逐行核对。同环境下可做确定性复验，跨设备检查数值差异。

`time_s` 为模拟完成时间，`updates` 为云更新次数，`steps` 为计费本地 SGD 步数。阈值为 Macro-F1 ≥ 0.88。`first_s`、`stable_s` 分别为首次和稳定达标时间，未达标留空。命令行 `stable` 给出稳达次数，`at/s` 只平均成功种子的时刻。`above_s` 为累计达标时间，`drops` 为从达标回落的次数。详细定义见[指标](design.md#4-指标与比较边界)。

## 限时与等训练量对照

以下是扩展实验的原始命令，保留按八次云更新平滑的对照。课程入口中的三条匹配路径按 128 台次平滑。两组结果需按[各自的条件](evaluation.md#按终端访问量统一预测窗口)解读。`dev_study.py` 从源码压缩包运行时若无 Git 元数据，会记录 `source_commit=null`。

<details>
<summary>按更新次数匹配、验证读出窗口及其他扩展实验</summary>

```powershell
$cpu = ".venv/Scripts/python.exe"
$gpu = "results/cuda-env/Scripts/python.exe"
$weak = @("scripts/dev_study.py", "--device", "cuda", "--deterministic", "--every-update", "--cuda-curve", "--wan-mbps", "1", "2")
$seeds = "457,458,459,460,461,462,463,464"
$strong = @("direct_pipeline_packed", "direct_rotation", "edge_dual_sync", "edge_dual_rank_k2")
$methods = @("fedavg", "fedprox", "scaffold", "track_a_hierfl") + $strong
& $gpu @weak --phase matched_time --seeds $seeds --methods @methods
& $gpu @weak --phase matched_visits --seeds $seeds --visits 1728 --methods @strong
& $cpu scripts/check_schedule.py --pattern "matched_visits.jsonl"
& $cpu scripts/plot_course.py results/matched_time.jsonl --visits results/matched_visits.jsonl
```

CPU 复现将两处 `& $gpu` 改为 `& $cpu`，并从 `$weak` 去掉 `"--device", "cuda"` 和 `"--cuda-curve"`。小规模试运行可将两批的 `$seeds` 同设为 `"457"`。图中每个时刻取当时最新的模型，右图按已聚合台次取值。两批均检查配对种子、配置与环境。用本机现有日志重绘时执行下列命令。

```powershell
$timed = @("results/gpu_classic457.jsonl", "results/gpu_open457.jsonl", "results/gpu_open461.jsonl", "results/gpu_rotation457.jsonl", "results/gpu_dual457.jsonl", "results/gpu_dual461.jsonl")
& .venv/Scripts/python.exe scripts/plot_course.py @timed --visits results/gpu_visits457.jsonl results/gpu_visitrotation457.jsonl
```

若只想复核[相同预测窗口](evaluation.md#按终端访问量统一预测窗口)，在主对照的限时日志基础上追加下列两种直连与两站缓冲即可，四站同步已在主对照中。下方使用 `matched_time`，本机已有的 `gpu_classic457` 和 `gpu_dual457`、`gpu_dual461` 合并读取时也包含所需记录。

```powershell
& $gpu @weak --phase gpu_mean457 --seeds $seeds --methods edge_dual_ema16
& $gpu @weak --phase gpu_meandirect457 --seeds $seeds --methods direct_pipeline_ema16 direct_rotation_ema16
& $cpu scripts/plot_course.py --matched-window results/matched_time.jsonl results/gpu_mean457.jsonl results/gpu_meandirect457.jsonl
& $cpu scripts/summarize_study.py --baseline edge_dual_rank_k2 --candidate edge_dual_ema16 --pattern matched_time.jsonl gpu_mean457.jsonl --output results/mean_window.json
```

### 访问次数与数据划分

以下命令使用上一节的四线程环境和变量，分别改变[数据划分与报告内覆盖](evaluation.md#设备上的数据怎样影响比较)、预测窗口、链路时延、直连排班和编码、[同批空闲时间的使用](evaluation.md#限额先耗尽时怎样用剩下的时间)。各组均在验证集逐更新评分。

```powershell
$pair = @("direct_pipeline_packed", "edge_dual_rank_k2")
& $gpu @weak --phase gpu_gentle457 --seeds 457,458,459,460 --methods @pair --alpha 0.3
& $gpu @weak --phase gpu_size457 --seeds 457,458,459,460 --methods @pair --partition quantity
& $gpu @weak --phase gpu_even457 --seeds 457,458,459,460 --methods @pair --partition iid
& $gpu @weak --phase gpu_distinct457 --seeds $seeds --methods edge_distinct
& $gpu @weak --phase gpu_mean32_469 --seeds 469,470,471,472 --total-mib 32 --methods edge_dual_ema16
& $gpu @weak --phase gpu_latency457 --seeds 457,458,459,460 --methods @pair --delay-ms 5 40
& $gpu @weak --phase gpu_tiers457 --seeds 457,458,459,460 --methods direct_tiers
& $gpu @weak --phase gpu_tiers461 --seeds 461,462,463,464 --methods direct_tiers
& $gpu @weak --phase gpu_rotate4_457 --seeds 457,458,459,460 --methods direct_rotation4
& $gpu @weak --phase gpu_rotate4_461 --seeds 461,462,463,464 --methods direct_rotation4
& $gpu @weak --phase gpu_lightedge457 --seeds 457,458,459,460 --methods edge_dual4_k2
& $gpu @weak --phase gpu_idle32_457 --total-mib 32 --seeds 457,458,459,460,461,462,463,464,469,470,471,472 --methods edge_dual_idle
```

## 弱回传同条件对照

[八种方法的对照](evaluation.md#弱回传同条件对照)使用开发种子 441–448、确定性 CUDA 和逐次更新评分。新机器可以在同一批中直接训练八种方法。已有本机日志时，只需运行第二段。绘图使用装有 Matplotlib 的 CPU 环境。

```powershell
$cpu = ".venv/Scripts/python.exe"
$gpu = "results/cuda-env/Scripts/python.exe"
$weak = @("scripts/dev_study.py", "--device", "cuda", "--deterministic", "--every-update", "--cuda-curve", "--wan-mbps", "1", "2")
$methods = @("fedavg", "fedprox", "scaffold", "track_a_hierfl", "direct_packed", "direct_pipeline_packed", "edge_packed_sync", "edge_packed")
& $gpu @weak --phase weak_matched --seeds 441,442,443,444,445,446,447,448 --methods @methods
& $cpu scripts/plot_course.py results/weak_matched.jsonl
```

本机复用了[紧凑封装实验](#弱回传下的封装和本地步数)的两种并行部署，`gpu_course441` 只补跑其余六种。下面的入口检查配置、环境、完成状态和配对种子，打印均值并生成 `docs/figures/service.png`。

```powershell
& .venv/Scripts/python.exe scripts/plot_course.py results/gpu_course441.jsonl results/gpu_weakpack441.jsonl results/gpu_weakpack445.jsonl
```

## 两级低秩上传

[两级低秩对照](evaluation.md#两级低秩上传)复用[总流量实验](#总流量与上报频率)中的两份 `gpu_open` 记录和上节的 `$weak`。下列命令增补两级低秩的两批、三批方案，回放账本，核对直接训练与开训预测，再绘制逐种子达标区间。

```powershell
& $gpu @weak --phase gpu_dual457 --seeds 457,458,459,460 --methods edge_dual_rank_k2 edge_dual_rank
& $gpu @weak --phase gpu_dual461 --seeds 461,462,463,464 --methods edge_dual_rank_k2
$rankLogs = @("results/gpu_open457.jsonl", "results/gpu_open461.jsonl", "results/gpu_dual457.jsonl", "results/gpu_dual461.jsonl")
& $cpu scripts/check_schedule.py --pattern "gpu_dual4*.jsonl"
& $cpu scripts/assess_topology.py --policy adaptive_dual --combine @rankLogs
& $cpu scripts/plot_course.py --uplinks @rankLogs
& $cpu scripts/summarize_study.py --pattern "gpu_open4*.jsonl" "gpu_dual4*.jsonl" --baseline edge_packed_k2 --candidate edge_dual_rank_k2 --output results/dual_uplink.json
```

[固定传输耗时的对照](evaluation.md#提升来自编码还是更多训练)按低秩和位图包的完整上行长度之比 `8005 / 10908` 设置速率。网关仍按实际字节计费。只在测量重建误差时运行 `profile_uploads.py`，输出按时间顺序三等分的均值，`full` 指全向量相对误差。

```powershell
& $gpu scripts/profile_uploads.py --gateway edge_packed_k2 --wan-mbps 1 2 --seed 457
& $gpu scripts/dev_study.py --device cuda --deterministic --every-update --cuda-curve --phase gpu_matchdual457 --seeds 457,458,459,460 --wan-mbps 0.733865053171984 2 --methods edge_dual_rank_k2
& $cpu scripts/check_schedule.py --pattern gpu_matchdual457.jsonl
```

[新种子上的带宽复核](evaluation.md#新种子上的带宽复核)用单独的 PowerShell 窗口运行以下命令。前一组[检查线程数的影响](evaluation.md#设备和复现检查)，后两组在同一线程设置下比较两档带宽。

```powershell
$gpu = "results/cuda-env/Scripts/python.exe"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$serial = @("scripts/dev_study.py", "--device", "cuda", "--deterministic", "--every-update", "--cuda-curve")
$matched = @("direct_pipeline_packed", "edge_dual_rank_k2")
& $gpu @serial --phase gpu_thread_dual461 --total-mib 32 --wan-mbps 1 2 --seeds 461 --methods @matched
& $gpu @serial --phase gpu_dualfast473 --wan-mbps 5 10 --seeds 473,474,475,476 --methods @matched
& $gpu @serial --phase gpu_dualweak473 --wan-mbps 1 2 --seeds 473,474,475,476 --methods @matched
& $gpu @serial --phase gpu_mean473 --wan-mbps 1 2 --seeds 473,474,475,476 --methods edge_dual_ema16 edge_dual_sync
& .venv/Scripts/python.exe scripts/assess_topology.py --policy adaptive_dual results/gpu_dualfast473.jsonl results/gpu_dualweak473.jsonl
```

## 总流量与上报频率

[同一条弱回传链路](evaluation.md#总流量与上报频率)上，可以用以下三条命令单独验证开训选择。默认执行 180 模拟秒。省略 `--device cuda` 可使用 CPU 环境。预测和实际部署的计费约定见[设计](design.md#时间与回传流量双重限制)。

```powershell
$example = @("scripts/run.py", "--method", "adaptive_packed", "--device", "cuda", "--deterministic", "--wan-mbps", "1", "2", "--seeds", "461", "--no-log")
& $gpu @example
& $gpu @example --total-mib 32
& $gpu @example --total-mib 32 --wan-mib 12
```

批量复现沿用上节的 `$weak` 和两个解释器。457–460 初筛，再用 461–464 复核。K 是网关每次上报前完成的本地批数，默认 3。复核时省去初筛的 K=1 和不受额外 WAN 限制影响的网关重复训练。

```powershell
$pair = @("direct_pipeline_packed", "edge_packed", "edge_packed_k2")
& $gpu @weak --phase gpu_total32_457 --seeds 457,458,459,460 --total-mib 32 --methods @pair edge_packed_k1
& $gpu @weak --phase gpu_open457 --seeds 457,458,459,460 --methods @pair
& $gpu @weak --phase gpu_factor32_457 --seeds 457,458,459,460 --total-mib 32 --methods direct_factor4 edge_factor4_k2
& $gpu @weak --phase gpu_joint457 --seeds 457,458,459,460 --total-mib 32 --wan-mib 12 --methods direct_pipeline_packed edge_packed_k2
& $gpu @weak --phase gpu_total32_461 --seeds 461,462,463,464 --total-mib 32 --methods @pair
& $gpu @weak --phase gpu_joint461 --seeds 461,462,463,464 --total-mib 32 --wan-mib 12 --methods direct_pipeline_packed
& $gpu @weak --phase gpu_open461 --seeds 461,462,463,464 --methods @pair
```

`--policy adaptive_packed` 在两种紧凑封装固定部署之间选择。K=2 的独立对照交给配对汇总。联合限额的三批网关引用同种子总量实验，先回放并验证新增 WAN 限制不改变轨迹。

```powershell
foreach ($start in 457,461) {
    & $cpu scripts/assess_topology.py --policy adaptive_packed "results/gpu_open$start.jsonl" "results/gpu_total32_$start.jsonl"
    & $cpu scripts/assess_topology.py --policy adaptive_packed "results/gpu_joint$start.jsonl" --gateway-reference "results/gpu_total32_$start.jsonl"
}
foreach ($prefix in "gpu_open", "gpu_total32_") {
    & $cpu scripts/summarize_study.py --pattern "${prefix}457.jsonl" "${prefix}461.jsonl" --baseline edge_packed --candidate edge_packed_k2 --output "results/${prefix}period.json"
}
```

两批低秩网关的限额实验复用上述固定直连记录。两次 `adaptive_dual` 实跑单独验证选路，仅在配对汇总时加入同种子日志。最后一组固定 WAN 额度比较两种上报周期。

```powershell
& $gpu @weak --phase gpu_dual32_457 --total-mib 32 --seeds 457,458,459,460 --methods edge_dual_rank_k2
& $gpu @weak --phase gpu_dual32_461 --total-mib 32 --seeds 461,462,463,464 --methods edge_dual_rank_k2
& $gpu @weak --phase gpu_choose_dual32 --total-mib 32 --seeds 461 --methods adaptive_dual
& $gpu @weak --phase gpu_choose_dualjoint --total-mib 32 --wan-mib 12 --seeds 461 --methods adaptive_dual
& $gpu @weak --phase gpu_boundary457 --total-mib 32 --wan-mib 26 --seeds 457,458,459,460,461,462,463,464 --methods direct_pipeline_packed
$gate = @("results/gpu_dual32_457.jsonl", "results/gpu_dual32_461.jsonl")
$direct = @("results/gpu_total32_457.jsonl", "results/gpu_total32_461.jsonl", "results/gpu_choose_dual32.jsonl")
& $cpu scripts/assess_topology.py --policy adaptive_dual --combine @direct @gate
$joint = @("results/gpu_joint457.jsonl", "results/gpu_joint461.jsonl", "results/gpu_choose_dualjoint.jsonl", "results/gpu_boundary457.jsonl")
& $cpu scripts/assess_topology.py --policy adaptive_dual @joint --gateway-reference $gate[0] --gateway-reference $gate[1]
& $gpu @weak --phase gpu_wan8_469 --seeds 469,470,471,472 --wan-mib 8 --methods edge_dual_rank_k2 edge_dual_rank
```

[比较本地训练长度和因子位宽](evaluation.md#限额先耗尽时怎样用剩下的时间)时，复用上述 32 MiB 基线和 8 MiB WAN 上报周期实验。四步与八步都采用两批上报。

```powershell
foreach ($start in 457,461) {
    $batch = ($start..($start + 3)) -join ","
    & $gpu @weak --phase "gpu_pair4_$start" --total-mib 32 --seeds $batch --methods edge_dual4_k2
    & $gpu @weak --phase "gpu_duallong$start" --total-mib 32 --seeds $batch --methods edge_dual_long
}
& $gpu @weak --phase gpu_combo457 --total-mib 32 --seeds 457,458,459,460 --methods direct_packed_scaled8 edge_dual4_long
& $gpu @weak --phase gpu_combo461 --total-mib 32 --seeds 461,462,463,464 --methods edge_dual4_long
& $gpu @weak --phase gpu_longwan8_469 --wan-mib 8 --seeds 469,470,471,472 --methods edge_dual_long
& $gpu @weak --phase gpu_openlong457 --seeds 457,458,459,460 --methods edge_dual_long
& $gpu @weak --phase gpu_cross32_469 --total-mib 32 --seeds 469,470,471,472 --methods edge_dual_rank_k2 edge_dual_long
& $cpu scripts/summarize_study.py --pattern "gpu_dual32_4*.jsonl" "gpu_duallong4*.jsonl" gpu_cross32_469.jsonl --baseline edge_dual_rank_k2 --candidate edge_dual_long --output results/long_visits.json
```

用新种子把已完成的云更新按剩余可用时间加权，比较[两种开训指标](design.md#开训前选择拓扑)。`best_count` 看终点，`best_held_count` 看全程时间平均 F1。`log_best_held_count` 用离线对数权重对照后一项。`--combine` 合并同一条件下分开的日志，不跨预算或环境。

```powershell
$midStudy = @("scripts/dev_study.py", "--device", "cuda", "--deterministic", "--every-update", "--cuda-curve", "--wan-mbps", "1.5", "3", "--total-mib", "32")
& $gpu @midStudy --phase gpu_service477 --seeds 477,478,479,480 --methods direct_pipeline_packed edge_dual_rank_k2
& $gpu @midStudy --phase gpu_service477check --seeds 477 --methods adaptive_service
& $cpu scripts/assess_topology.py --policy adaptive_service --combine results/gpu_service477.jsonl results/gpu_service477check.jsonl
& $gpu scripts/dev_study.py --device cuda --deterministic --every-update --cuda-curve --wan-mbps 2 4 --total-mib 32 --phase gpu_order481 --seeds 481,482,483,484 --methods direct_pipeline_packed edge_dual_rank_k2
& $cpu scripts/assess_topology.py --policy adaptive_service results/gpu_order481.jsonl
```

[中间带宽复核](evaluation.md#开训前能否选对路径)沿用上面的 `$pair`，将上下行改为 1.5/3 Mbps。两次只改数据划分。

```powershell
$mid = @("scripts/dev_study.py", "--device", "cuda", "--deterministic", "--every-update", "--cuda-curve", "--wan-mbps", "1.5", "3", "--seeds", "465,466,467,468")
& $gpu @mid --phase gpu_mid465 --methods @pair
& $gpu @mid --phase gpu_midgentle465 --alpha 0.3 --methods @pair
```

## 复核拓扑和带宽

以下配对在确定性 GPU 环境中逐次对验证集评分，终点由 CPU 复核。只想快速走通流程时，把 `$repeat` 改成单个开发种子，并换个输出名。已有日志时定义好 `$gpu` 后直接执行回放命令。作图需要完整的八个种子和含 Matplotlib 的 CPU 环境。

```powershell
$gpu = "results/cuda-env/Scripts/python.exe"
$study = @("scripts/dev_study.py", "--device", "cuda", "--deterministic", "--jobs", "1")
$repeat = "441,442,443,444,445,446,447,448"
$curve = @("--every-update", "--cuda-curve", "--seeds", $repeat)
& $gpu @study @curve --phase gpu_rep441 --methods edge_rank8 edge_rank8_ef edge_links_ema8 direct_rank8 direct_rank8_ef
& $gpu @study @curve --phase gpu_ready441 --methods edge_eager_rank8
& $gpu @study @curve --phase gpu_slowrep441 --wan-mbps 1 2 --methods direct_rank8 direct_rank8_ef edge_rank8_ef edge_eager_rank8 edge_eager
```

```powershell
foreach ($phase in "gpu_rep441", "gpu_ready441", "gpu_slowrep441") {
    & $gpu scripts/check_schedule.py --pattern "$phase.jsonl"
}
& $gpu scripts/summarize_study.py --pattern gpu_rep441.jsonl gpu_ready441.jsonl --baseline direct_rank8_ef --output results/normal_pairs.json
& $gpu scripts/summarize_study.py --pattern gpu_slowrep441.jsonl --baseline direct_rank8_ef --output results/weak_pairs.json
```

`dev_study.py` 只运行验证集。`--every-update` 逐次评分，`--cuda-curve` 让中间评分也用 GPU。`check_schedule.py` 依据每次运行的配置和编码长度回放排班与计费。`summarize_study.py` 只配对同配置、同种子且都完成的训练，`failed_runs` 单列失败。`baseline_convergence` 与 `candidate_convergence` 中的 `first` 是首次达到，`sustained` 是最后一次低于目标后的首次达到，均列次数和达标者的平均耗时。某一阈值无人达到时均值留空。同名原始日志会阻止覆盖，重跑时更换 `--phase` 并同步调整复核文件名。

### 流水直连与拓扑选择

使用上面的 `$gpu`、`$study`、`$curve`。前两组复用 441–448 和上面两档带宽的基准记录。第三条命令独立复核修复过的低秩基向量计算，保留原失败行，445 重跑用于对比轨迹。

```powershell
& $gpu @study @curve --phase gpu_pipeweak441 --wan-mbps 1 2 --methods direct_pipeline direct_pipeline_decay
& $gpu @study @curve --phase gpu_pipe441 --methods direct_pipeline_decay direct_pipeline
& $gpu @study --every-update --cuda-curve --phase gpu_basis446 --methods edge_rank8 --seeds 446,445
& $gpu scripts/check_schedule.py --pattern "gpu_pipe*441.jsonl"
& .venv/Scripts/python.exe scripts/plot_topology.py
& $gpu scripts/summarize_study.py --pattern gpu_pipe441.jsonl gpu_rep441.jsonl --baseline direct_pipeline_decay --output results/pipe_fast.json
& $gpu scripts/summarize_study.py --pattern gpu_pipeweak441.jsonl gpu_slowrep441.jsonl --baseline direct_pipeline_decay --output results/pipe_weak.json
```

新开发种子 449–452 用于在未参与规则设计的排班上验证。两个固定方法都运行，按预测选中其中一条的轨迹。中间带宽还通过 `adaptive` 入口再独立训练一次，验证选择与整条曲线。单次运行使用 `& $gpu scripts/run.py --device cuda --deterministic --method adaptive --wan-mbps 1 2 --seeds 449 --no-log`。将 `1 2` 改为 `5 10` 可核验默认条件。入口打印所选路径及两种预计云更新次数。

```powershell
$probe = @("--every-update", "--cuda-curve", "--seeds", "449,450,451,452")
& $gpu @study @probe --phase gpu_routemid449 --wan-mbps 1.5 3 --methods direct_pipeline_decay edge_rank8_ef adaptive
& $gpu @study @probe --phase gpu_routeweak449 --wan-mbps 1 2 --methods direct_pipeline_decay edge_rank8_ef
& $gpu @study @probe --phase gpu_routefast449 --wan-mbps 5 10 --methods direct_pipeline_decay edge_rank8_ef
& $gpu scripts/check_schedule.py --pattern "gpu_route*449.jsonl"
& .venv/Scripts/python.exe scripts/assess_topology.py results/gpu_routeweak449.jsonl results/gpu_routemid449.jsonl results/gpu_routefast449.jsonl
```

[策略评估](../scripts/assess_topology.py)先核对两份预测和实际账单，再汇总线上会选择的单条轨迹。每个文件是一种网络条件，`best_count` 表示选中终点较高方法的次数，`mean_gap_to_best` 是与先看结果再选的平均 Macro-F1 差距。两者仅在评估时计算。额外的中间带宽复核如下。

```powershell
& $gpu @study --every-update --cuda-curve --phase gpu_routemid453 --wan-mbps 1.5 3 --methods direct_pipeline_decay edge_rank8_ef --seeds 453,454,455,456
& $gpu @study @probe --phase gpu_routealpha449 --wan-mbps 1.5 3 --alpha 0.3 --methods direct_pipeline_decay edge_rank8_ef
& .venv/Scripts/python.exe scripts/assess_topology.py results/gpu_routemid453.jsonl results/gpu_routealpha449.jsonl
```

### 时间和回传流量双重限制

沿用 `$gpu`、`$study`、`$curve`。带宽由 `--wan-mbps` 设置，流量上限由 `--wan-mib` 设置。以下固定默认带宽，12 MiB 的两个部署都从头训练。32、64 MiB 的两站缓冲沿用 `gpu_rep441`，下方命令会验证加入上限后每次更新的参与、时刻、步数、退火系数与最终账本。如需独立重训，可在对应直连命令的 `--methods` 后追加 `edge_rank8_ef` 并单独评估。

```powershell
$first = @("--every-update", "--cuda-curve", "--seeds", "441,442,443,444")
$visits = @("direct_pipeline_decay", "direct_pipeline_long", "direct_pipeline_small")
& $gpu @study @first --phase gpu_cap12a441 --wan-mib 12 --methods @visits edge_rank8_ef
& $gpu @study @first --phase gpu_cap32a441 --wan-mib 32 --methods @visits
& $gpu @study @first --phase gpu_cap32scale441 --wan-mib 32 --methods direct_pipeline_scaled
& $gpu @study --every-update --cuda-curve --seeds 445,446,447,448 --phase gpu_cap32a445 --wan-mib 32 --methods direct_pipeline_decay
& $gpu @study @curve --phase gpu_cap64a441 --wan-mib 64 --methods direct_pipeline_decay
$cpu = ".venv/Scripts/python.exe"
& $cpu scripts/assess_topology.py results/gpu_cap12a441.jsonl
& $cpu scripts/assess_topology.py results/gpu_cap32a441.jsonl results/gpu_cap32a445.jsonl results/gpu_cap64a441.jsonl --gateway-reference results/gpu_rep441.jsonl
& $cpu scripts/summarize_study.py --pattern gpu_cap32a441.jsonl gpu_cap32scale441.jsonl --baseline direct_pipeline_decay --output results/visits32.json
& $cpu scripts/plot_budget.py
```

`assess_topology.py` 提取两条固定路径与可选的 `adaptive` 实跑。访问长度等其他消融由 `summarize_study.py` 统计。作图另需 `gpu_pipe441`。实跑选择器可用 `& $gpu scripts/run.py --method adaptive --wan-mib 32 --device cuda --deterministic --seeds 441 --no-log`。要复核两条分支的逐次曲线，可用下列命令把重复运行只用于核对。

```powershell
foreach ($limit in 32,64) {
    & $gpu @study --every-update --cuda-curve --phase "gpu_verifywan${limit}_441" --wan-mib $limit --seeds 441 --methods adaptive
}
& $cpu scripts/assess_topology.py results/gpu_cap32a441.jsonl results/gpu_cap32a445.jsonl results/gpu_verifywan32_441.jsonl results/gpu_cap64a441.jsonl results/gpu_verifywan64_441.jsonl --gateway-reference results/gpu_rep441.jsonl
```

### 弱回传下的封装和本地步数

沿用 `$gpu`、`$study`、`$first`、`$cpu`。四步参照取 `gpu_pipeweak441` 和 `gpu_slowrep441`。两步实验遇到非有限增量时记录该次失败并继续其他配对。汇总中 `failed_runs` 包含未完成的训练，某方法全部失败就没有对应的均值行。

```powershell
& $gpu @study @first --phase gpu_weaksteps441 --wan-mbps 1 2 --methods direct_pipeline_short direct_pipeline_short_fixed edge_rank8_short_fixed edge_rank8_short
& $gpu @study @first --phase gpu_weakpack441 --wan-mbps 1 2 --methods direct_pipeline_packed edge_packed
& $gpu @study --every-update --cuda-curve --seeds 445,446,447,448 --phase gpu_weakpack445 --wan-mbps 1 2 --methods direct_pipeline_packed edge_packed
& $cpu scripts/check_schedule.py --pattern "gpu_weakpack44*.jsonl"
& $cpu scripts/summarize_study.py --pattern gpu_pipeweak441.jsonl "gpu_weakpack44*.jsonl" --baseline direct_pipeline_decay --candidate direct_pipeline_packed --output results/packed_direct.json
& $cpu scripts/summarize_study.py --pattern gpu_slowrep441.jsonl "gpu_weakpack44*.jsonl" --baseline edge_rank8_ef --candidate edge_packed --output results/packed_gateway.json
```

</details>

<a name="replay"></a>

## 补充实验的 CPU 基线与组合筛选

<details>
<summary>复核早期 18 种方法的日志，或从头复现筛选过程</summary>

### 已有日志

本机首批 17 种方法和追加的三批同步对照分别存放。下面的命令读取两份日志，重算 18 种方法的汇总、九组配对差异和交互效应，回放融合方法的通信账本，并在 `results/` 生成图。无需训练。

```powershell
$cpu = ".venv/Scripts/python.exe"
& $cpu scripts/pathfind.py --summarize results/team_val.jsonl results/team_val_k3.jsonl
& $cpu scripts/check_schedule.py --pattern "team_val*.jsonl"
& $cpu scripts/plot_team.py --output results/team-combinations.png
```

### 从头训练筛选组合

按[方法表](../scripts/pathfind.py)和开发种子 1–4 运行 72 次，一批即可覆盖完整主表。按设备选择其中一组命令。批量入口记录版本、参数和环境，每次训练完成即写盘。允许在本地改动上试跑，此时日志标记 `source_commit=null`，另存基础版本与改动文件名。仅凭基础版本不能还原未提交的改动。重复运行时换一个未使用的日志名，复核命令也使用相同文件名。

```powershell
# CPU
& $cpu scripts/pathfind.py --jobs 4 --output results/team_cpu.jsonl
& $cpu scripts/check_schedule.py --pattern team_cpu.jsonl
```

```powershell
# GPU
& $gpu scripts/pathfind.py --device cuda --jobs 1 --output results/team_cuda.jsonl
& $gpu scripts/check_schedule.py --pattern team_cuda.jsonl
```

每批自动生成以 `_summary.json` 结尾的摘要。绘图使用 CPU 环境中的 Matplotlib，例如 `& $cpu scripts/plot_team.py --input results/team_cuda_summary.json --output results/team_cuda.png`。

</details>

## 机制对照的公共参数

按主题选择需要的对照，组合定义见[方法表](../tracks/__init__.py)。每个 `--phase X` 对应 `results/X.jsonl`。回放使用 `& $gpu scripts/check_schedule.py --pattern X.jsonl`。对照跨文件时，可按上面的汇总例子在 `--pattern` 后列出多个文件名，按需要指定 `--candidate` 和 `--seeds`。

以下各节共用[拓扑实验](#复核拓扑和带宽)开头的 `$gpu` 和 `$study`，并使用以下开发种子。

```powershell
$first = "425,426,427,428"
$second = "429,430,431,432"
$dense = @("--every-update", "--cuda-curve", "--seeds", "437,438,439,440")
```

<details>
<summary>终端编码、直连、输出平滑和上传时机</summary>

### 终端差分和三值传输

每组只与相同条件下的对应方法配对。按报告数限制时，位宽实验保持步数一致，`same_steps_and_bytes` 会在传输量变化时返回 false。

```powershell
& $gpu @study --phase gpu_lan4_480 --reports 480 --methods edge_lan4 edge_lan4_model --seeds $second
& $gpu @study --phase gpu_lan4_560 --reports 560 --methods edge_lan4 --seeds $first
& $gpu @study --phase gpu_ternary480 --reports 480 --methods edge_ternary_down edge_ternary_up edge_ternary_lan edge_ternary --seeds $second
& $gpu @study --phase gpu_ef480 --reports 480 --methods edge_ternary_lan_ef edge_ternary_ef --seeds $second
& $gpu @study --phase gpu_timed437 --methods fedavg edge_buffer4_ema edge_buffer2_ema edge_lan4 --seeds 437,438,439,440
```

### 强化直连与下行位宽

```powershell
& $gpu @study --phase gpu_direct437 --methods direct_polar4 direct_polar4_full --seeds 437,438,439,440
& $gpu @study --phase gpu_direct2_437 --methods direct_ternary_down --seeds 437,438,439,440
& $gpu @study --phase gpu_links480 --reports 480 --methods edge_ternary_links --seeds $second
& $gpu @study --phase gpu_links437 --methods edge_ternary_down edge_ternary_links edge_ternary --seeds 437,438,439,440
& $gpu @study --phase gpu_mixed480 --reports 480 --methods edge_ternary_mixed edge_ternary_int3 --seeds $second
& $gpu scripts/summarize_study.py --pattern gpu_links480.jsonl gpu_mixed480.jsonl --baseline edge_ternary_links --output results/gpu_mixed_pairs.json
& $gpu scripts/summarize_study.py --pattern gpu_direct437.jsonl gpu_direct2_437.jsonl gpu_timed437.jsonl gpu_links437.jsonl --baseline direct_ternary_down --output results/gpu_direct_pairs.json
```

### 逐次更新与输出平滑

```powershell
& $gpu @study @dense --phase gpu_dense437 --methods direct_polar4 edge_lan4 edge_ternary_links direct_ternary_down
& $gpu @study @dense --phase gpu_smooth437 --methods edge_links_ema8 edge_lan4_ema8 direct_ternary_ema8
& $gpu scripts/summarize_study.py --pattern gpu_dense437.jsonl gpu_smooth437.jsonl --baseline direct_ternary_down --output results/gpu_dense_pairs.json
& $cpu scripts/plot_thresholds.py
& $gpu @study @dense --phase gpu_cache437 --methods edge_cache_half edge_cache_full
& $gpu scripts/summarize_study.py --pattern gpu_smooth437.jsonl gpu_cache437.jsonl --baseline edge_links_ema8 --output results/gpu_cache_pairs.json
```

### 同一总流量上限

哈希表右侧为一份站点报告消耗的 LAN + WAN 总字节。两份为一次更新，在开工前将 100 MiB 换算为可完整完成的报告数。各组的 `report_budget` 不同，独立回放并按种子比较终点。

```powershell
$bytes = @{
    edge_lan4 = 290913
    edge_ternary_links = 223930
    edge_ternary_int3 = 195232
    edge_ternary = 166516
}
foreach ($method in $bytes.Keys) {
    $n = 2 * [math]::Floor(100MB / (2 * $bytes[$method]))
    & $gpu @study --phase "gpu_cap100_$n" --reports $n --methods $method --seeds $second --every-update --cuda-curve
}
```

### 本地训练长度和矩阵上传

```powershell
& $gpu @study @dense --phase gpu_visit437 --methods edge_visit4 edge_visit8 edge_visit10
& $gpu scripts/profile_uploads.py
& $gpu @study @dense --phase gpu_rank437 --methods edge_rank8 direct_rank8 edge_rank4 direct_rank4
& $gpu @study @dense --phase gpu_slow437 --wan-mbps 1 2 --methods direct_ternary_ema8 direct_rank8 edge_links_ema8 edge_rank8
& $gpu scripts/summarize_study.py --pattern gpu_slow437.jsonl --baseline direct_rank8 --output results/gpu_slow_pairs.json
& $gpu scripts/summarize_study.py --pattern gpu_smooth437.jsonl gpu_rank437.jsonl --baseline edge_links_ema8 --output results/gpu_rank_pairs.json
```

### 低秩反馈与就绪即传

```powershell
& $gpu @study @dense --phase gpu_rankef437 --methods edge_rank8_ef edge_rank4_ef
& $gpu @study @dense --phase gpu_early437 --methods edge_eager edge_eager_rank8
& $gpu @study @dense --phase gpu_slowearly437 --wan-mbps 1 2 --methods edge_rank8_ef edge_eager_rank8 edge_eager
& $gpu @study @dense --phase gpu_directef437 --methods direct_rank8_ef
& $gpu @study @dense --phase gpu_slowdirectef437 --methods direct_rank8_ef --wan-mbps 1 2
& $gpu scripts/summarize_study.py --pattern gpu_rank437.jsonl gpu_rankef437.jsonl gpu_early437.jsonl gpu_directef437.jsonl --baseline edge_rank8_ef --output results/gpu_early_pairs.json
& $gpu scripts/summarize_study.py --pattern gpu_slow437.jsonl gpu_slowearly437.jsonl gpu_slowdirectef437.jsonl --baseline edge_rank8_ef --output results/gpu_slowearly_pairs.json
& $gpu @study --every-update --cuda-curve --phase gpu_early536 --reports 536 --wan-mbps 1 2 --methods edge_rank8_ef edge_eager_rank8 --seeds 437,438,439,440,442
```

</details>

<details>
<summary>同步与异步、等工作量、数据异质性</summary>

### 分站时钟与异步更新

417、419 用于初筛。分块量化前出现非有限值时，日志记录失败并继续下一个种子。失败不计入得分。425–428 比较四站同步、两站固定减半和两站按版本降权。

```powershell
& $gpu @study --phase gpu_events --methods uplink_scale_delta4 edge_buffer4 edge_buffer2 --seeds 417,419
& $gpu @study --phase gpu_arrival --methods edge_async edge_buffer2_decay edge_async_decay --seeds 417,419
& $gpu @study --phase gpu_buffer_check --methods edge_buffer4 edge_buffer2_half edge_buffer2_decay --seeds $first
& $gpu @study --phase gpu_buffer_switch --methods edge_sync_then_buffer --seeds $first
& $gpu @study --phase gpu_timed_ema --methods edge_buffer2_ema edge_buffer4_ema --seeds $first
& .venv/Scripts/python.exe scripts/plot_convergence.py
```

### 等工作量和云端输出平滑

[固定训练步数与通信量](evaluation.md#固定训练步数与通信量)采用下列两组开发种子。`--reports` 只用于分站时钟，须能组成完整的缓冲组，等次数模式还须覆盖整轮四站。默认按报告进度退火，单独用 `--keep-clock-decay` 复核原时钟下的排序。

```powershell
& $gpu @study --phase gpu_equal560 --reports 560 --methods edge_buffer4 edge_buffer2_decay edge_buffer2_half --seeds $first
& $gpu @study --phase gpu_equal560_balanced --reports 560 --methods edge_buffer2_balanced --seeds $first
& $gpu @study --phase gpu_equal480 --reports 480 --methods edge_buffer4 edge_buffer2_decay edge_buffer2_balanced --seeds $second
& $gpu @study --phase gpu_clock560 --reports 560 --keep-clock-decay --methods edge_buffer4 edge_buffer2_decay --seeds $first
foreach ($n in 560, 480) {
    $seeds = if ($n -eq 560) { $first } else { $second }
    & $gpu @study --phase "gpu_equal${n}_frequency" --reports $n --methods edge_buffer2_frequency --seeds $seeds
    & $gpu @study --phase "gpu_equal${n}_ema" --reports $n --methods edge_buffer2_ema edge_buffer4_ema --seeds $seeds
}
```

配对汇总的 `same_steps_and_bytes` 核对最后一次更新的原始步数、LAN 和 WAN 字节数。按报告数退火时，`gpu_equal480*.jsonl`、`gpu_equal560*.jsonl` 各自与 `edge_buffer4_ema` 配对。按时间退火的组单独汇总。

弱回传复核换用 433–436，保持两种预测模型的平滑规则相同。

```powershell
& $gpu @study --phase gpu_weak392 --wan-mbps 1 2 --reports 392 --methods edge_buffer4_ema edge_buffer2_ema --seeds 433,434,435,436
```

### 异质性与聚合方式

复用 `gpu_equal480_ema.jsonl` 作为 α=0.1 参照。同名种子对应不同划分时分别配对，避免把多个条件当作独立种子。

```powershell
$compare = @("--reports", "480", "--methods", "edge_buffer4_ema", "edge_buffer2_ema", "--seeds", $second)
& $gpu @study @compare --phase gpu_alpha03_480 --alpha 0.3
& $gpu @study @compare --phase gpu_alpha10_480 --alpha 1
& $gpu @study @compare --phase gpu_quantity480 --partition quantity
& $gpu @study @compare --phase gpu_iid480 --partition iid
& $gpu @study --phase gpu_arrivals480 --reports 480 --methods edge_async_quarter edge_async_ema edge_buffer2_half_ema --seeds $second
& $gpu @study --phase gpu_scale480 --reports 480 --methods edge_async_scaled edge_buffer2_scaled --seeds $second
& $gpu @study --phase gpu_prior480 --reports 480 --methods edge_prior_sqrt edge_prior edge_batch_mass --seeds $second
& $gpu @study --phase gpu_fade480 --reports 480 --methods edge_prior_decay --seeds $second
```

</details>

<details>
<summary>基础排班、两级上行、网关更新和回传带宽</summary>

## GPU 排班与云端更新对照

401–408 沿用原 GPU 算子，409 起使用确定性选项。初筛各自配对，正差值表示候选方法得分更高。

```powershell
& $gpu scripts/dev_study.py --device cuda --phase gpu_ablation --methods fedavg cycle_polar compact_aligned aligned_polar --seeds 401,402,403,404 --jobs 1
```

## 两级上行压缩

前两行对应同一组开发种子的初筛与端边补充对照。第三行用新种子独立复核两端同时压缩的效果。已有相应日志时跳过训练。

```powershell
& $gpu scripts/dev_study.py --device cuda --phase gpu_bitmap --methods aligned_polar aligned_polar_bitmap16 aligned_polar_bitmap8 --seeds 405,406,407,408 --jobs 1
& $gpu scripts/dev_study.py --device cuda --phase gpu_bitmap_lan --methods aligned_polar_bitmap8_lan50 --seeds 405,406,407,408 --jobs 1
& $gpu @study --phase gpu_repeatable --methods aligned_polar aligned_polar_bitmap8_lan50 --seeds 409,410,411,412
```

### 端边和云端的分块 INT4 增量

沿用确定性 CUDA。先在 409–412 复用上面的参照。413–416 每个种子单独启动，交换两种端边上行方法的先后次序，随后单独补跑云端差分下行。417–420 同时复核原参照、两级上行压缩和增加云端差分下行的组合。

```powershell
& $gpu @study --phase gpu_int4 --methods aligned_polar_bitmap8_lan_int4 --seeds 409,410,411,412
foreach ($seed in 413,414,415,416) {
    $methods = @("aligned_polar_bitmap8_lan50","aligned_polar_bitmap8_lan_int4")
    if ($seed -in 414,415) { [array]::Reverse($methods) }
    & $gpu @study --phase "gpu_nibble_$seed" --methods @methods --seeds $seed
    if ($LASTEXITCODE -ne 0) {throw "训练失败，种子 $seed"}
}
& $gpu @study --phase gpu_nibble_cloud --methods aligned_polar_delta4 --seeds 413,414,415,416
& $gpu @study --phase gpu_delta4_confirm --methods aligned_polar aligned_polar_bitmap8_lan_int4 aligned_polar_delta4 --seeds 417,418,419,420
& $gpu @study --phase gpu_delta4_model --methods aligned_polar_model4 --seeds 417,418,419,420
```

### 改变客户端数据划分

复用 417–420 的初始模型、设备速度与验证集，只把 α 从 0.1 改为 1.0。划分统计可从 `load_federated_dataset` 返回的 `client_class_dist` 和 `client_train` 复核。每个种子先对 24 台设备的最高类别占比取均值，再计算这 24 个样本数的总体标准差。两个指标分别在种子间等权平均。

```powershell
& $gpu @study --phase gpu_heterogeneity --methods aligned_polar aligned_polar_delta4 --alpha 1.0 --seeds 417,418,419,420
```

### 端边并发与回传带宽

使用同一份 180 秒配置，α=0.1。复用分块 INT4 对照的 `gpu_delta4_confirm.jsonl` 和 `gpu_nibble_cloud.jsonl`，用 `--pattern` 同时指定各组输入。配对时保证同种子、同配置。单任务模式复用当前 Python 进程，`--jobs` 大于 1 时仍用独立进程。

先观察 417、419 上的网关更新，再只补跑延后放大的另外六次训练。

```powershell
& $gpu @study --phase gpu_width --methods flexible_delta4 parallel_delta4 parallel_delta4_long --seeds 417,419
& $gpu @study --phase gpu_width_edge --methods deferred_delta4 uplink_scale_delta4 --seeds 417,419
& $gpu @study --phase gpu_scale_check --methods uplink_scale_delta4 --seeds 413,414,415,416,418,420
& $gpu scripts/summarize_study.py --pattern gpu_delta4_confirm.jsonl "gpu_width*.jsonl" --baseline aligned_polar_delta4 --seeds 417,419 --alpha 0.1 --output results/gpu_width_pairs.json
& $gpu scripts/summarize_study.py --pattern "gpu_width*.jsonl" --baseline deferred_delta4 --candidate parallel_delta4 --seeds 417,419 --alpha 0.1 --output results/gpu_parallel_pairs.json
& $gpu scripts/summarize_study.py --pattern gpu_nibble_cloud.jsonl gpu_delta4_confirm.jsonl gpu_scale_check.jsonl --baseline aligned_polar_delta4 --candidate uplink_scale_delta4 --seeds 413,414,415,416,418,420 --alpha 0.1 --output results/gpu_scale_pairs.json
```

改变共享回传上下行带宽，单位为 Mbps。先用 417–420 隔离网络影响，再用 421–424 复核并单独检验增量放大的位置。两个网络条件的日志分开汇总。

```powershell
& $gpu @study --phase gpu_wan_slow --wan-mbps 1 2 --methods aligned_polar aligned_polar_delta4 --seeds 417,418,419,420
& $gpu @study --phase gpu_wan_confirm --wan-mbps 1 2 --methods aligned_polar aligned_polar_delta4 uplink_scale_delta4 --seeds 421,422,423,424
```

</details>

## 测试与历史复现

开发种子默认为 1–4，扩展时避开[配置](../configs/default.yaml)中的保留种子。冻结方法后，对每个入选方法运行 `run.py --split test`，不指定 `--seeds` 时自动使用 301–305。测试入口只评价最终模型。

12k 历史结果保留原来的两套运行环境、脚本和参数，按[云端方向与调度分支](https://github.com/EternalZCL/zzr-edgefl-client-selection/blob/a5a55ce/docs/reproduction.md)和[低精度传输与尾段平均分支](https://github.com/EternalZCL/zzr-edgefl-client-selection/blob/3d0e10d/docs/reproduction.md)对应的提交复现。新框架变更了消息计费和 FP16 广播起点，仅改回训练样本数不能复原旧实验。
