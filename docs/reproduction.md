# 环境与复现

查看[评测结果](evaluation.md)无需安装环境。本机可直接[用已有日志复核](#replay)。从头运行时，在仓库根目录打开 PowerShell，选择 CPU 或 GPU。数据、环境和日志均不随 Git 分发。

## CPU

默认使用 CPU。本机已有 `.venv`，新机器先执行 `uv sync --locked --default-index https://mirrors.aliyun.com/pypi/simple/`。

```powershell
$cpu = ".venv/Scripts/python.exe"
& $cpu scripts/run.py --method aligned_polar --seeds 1 --budget 12 --no-log
```

首次训练自动下载 Fashion-MNIST 训练文件至 `data/fashion_mnist/`。以上命令用 12 模拟秒检查流程，只在验证集评分，不写日志。去掉 `--budget 12` 即使用[默认配置](../configs/default.yaml)的完整预算。单元测试用 `& $cpu -m unittest discover -s tests -v`。

主表环境为 Windows 11、i9-14900HX（24 核、32 线程）、32 GiB、Python 3.12.11、PyTorch 2.15.0+cpu、NumPy 2.5.5。每个进程最多 4 个 PyTorch CPU 线程，首批 4 个进程，补充实验 2 个进程。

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

<a name="replay"></a>

## 已有日志，直接复核主表

本机首批 17 种方法和追加的三批同步对照分别存放。下面的命令读取两份日志，重算 18 种方法的汇总、九组配对差异和交互效应，回放融合方法的通信账本，并在 `results/` 生成图。无需训练。

```powershell
$cpu = ".venv/Scripts/python.exe"
& $cpu scripts/pathfind.py --summarize results/team_val.jsonl results/team_val_k3.jsonl
& $cpu scripts/check_schedule.py --pattern "team_val*.jsonl"
& $cpu scripts/plot_team.py --output results/team-combinations.png
```

## 从头训练整组实验

按[方法表](../scripts/pathfind.py)和开发种子 1–4 运行 72 次，一批即可覆盖完整主表。下列命令二选一。批量入口记录版本、参数和环境，每次训练完成即写盘。允许在本地改动上试跑，此时日志标记 `source_commit=null`，另存基础版本与改动文件名。仅凭基础版本不能还原未提交的改动。重复运行时换一个未使用的日志名，复核命令也使用相同文件名。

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

## GPU 排班与云端更新对照

使用上文的 `$gpu`。首次运行第一行，已有 `gpu_ablation.jsonl` 时直接从账本回放开始。每次配对都用相同的四个开发种子，正差值表示 `aligned_polar` 得分更高。

```powershell
& $gpu scripts/dev_study.py --device cuda --phase gpu_ablation --methods fedavg cycle_polar compact_aligned aligned_polar --seeds 401,402,403,404 --jobs 1
& $gpu scripts/check_schedule.py --pattern gpu_ablation.jsonl
foreach ($base in "fedavg", "cycle_polar", "compact_aligned") {
    & $gpu scripts/summarize_study.py --pattern gpu_ablation.jsonl --baseline $base --candidate aligned_polar --seeds 401,402,403,404 --alpha 0.1 --output "results/gpu_ablation_vs_$base.json"
}
```

`dev_study.py` 逐轮记录诊断，只开放验证集。`run.py` 默认追加到 `results/experiments.jsonl`。两者共用[方法表](../tracks/__init__.py)，可用 `--help` 查看选项。

## 两级上行压缩

前两行对应同一组开发种子的初筛与端边补充对照。第三行用新种子独立复核两端同时压缩的效果。已有相应日志时跳过训练。

```powershell
& $gpu scripts/dev_study.py --device cuda --phase gpu_bitmap --methods aligned_polar aligned_polar_bitmap16 aligned_polar_bitmap8 --seeds 405,406,407,408 --jobs 1
& $gpu scripts/dev_study.py --device cuda --phase gpu_bitmap_lan --methods aligned_polar_bitmap8_lan50 --seeds 405,406,407,408 --jobs 1
& $gpu scripts/dev_study.py --device cuda --deterministic --phase gpu_repeatable --methods aligned_polar aligned_polar_bitmap8_lan50 --seeds 409,410,411,412 --jobs 1
```

两组结果分开复核。初筛汇总以原方案为参照，分别列出三个变体的配对差。

```powershell
& $gpu scripts/check_schedule.py --pattern "gpu_bitmap*.jsonl"
& $gpu scripts/summarize_study.py --pattern "gpu_bitmap*.jsonl" --baseline aligned_polar --seeds 405,406,407,408 --alpha 0.1 --output results/gpu_bitmap_pairs.json
& $gpu scripts/check_schedule.py --pattern gpu_repeatable.jsonl
& $gpu scripts/summarize_study.py --pattern gpu_repeatable.jsonl --baseline aligned_polar --candidate aligned_polar_bitmap8_lan50 --seeds 409,410,411,412 --alpha 0.1 --output results/gpu_repeatable_pairs.json
```

### 端边和云端的分块 INT4 增量

沿用确定性 CUDA。先在 409–412 复用上面的参照。413–416 每个种子单独启动，交换两种端边上行方法的先后次序，随后单独补跑云端差分下行。417–420 同时复核原参照、两级上行压缩和增加云端差分下行的组合。

```powershell
& $gpu scripts/dev_study.py --device cuda --deterministic --phase gpu_int4 --methods aligned_polar_bitmap8_lan_int4 --seeds 409,410,411,412 --jobs 1
foreach ($seed in 413,414,415,416) {
    $methods = @("aligned_polar_bitmap8_lan50","aligned_polar_bitmap8_lan_int4")
    if ($seed -in 414,415) { [array]::Reverse($methods) }
    & $gpu scripts/dev_study.py --device cuda --deterministic --phase "gpu_nibble_$seed" --methods @methods --seeds $seed --jobs 1
    if ($LASTEXITCODE -ne 0) {throw "训练失败，种子 $seed"}
}
& $gpu scripts/dev_study.py --device cuda --deterministic --phase gpu_nibble_cloud --methods aligned_polar_delta4 --seeds 413,414,415,416 --jobs 1
& $gpu scripts/dev_study.py --device cuda --deterministic --phase gpu_delta4_confirm --methods aligned_polar aligned_polar_bitmap8_lan_int4 aligned_polar_delta4 --seeds 417,418,419,420 --jobs 1
& $gpu scripts/dev_study.py --device cuda --deterministic --phase gpu_delta4_model --methods aligned_polar_model4 --seeds 417,418,419,420 --jobs 1
```

已有日志可直接回放。417–420 分别对比整套改动、只换云下行和同为 INT4 时发送完整模型或变化量。最后一项同时核对逐轮步数、字节、计费时刻和步幅。

```powershell
& $gpu scripts/check_schedule.py --pattern gpu_int4.jsonl
& $gpu scripts/check_schedule.py --pattern "gpu_nibble_*.jsonl"
& $gpu scripts/check_schedule.py --pattern "gpu_delta4_*.jsonl"
& $gpu scripts/summarize_study.py --pattern "gpu_nibble_41?.jsonl" --baseline aligned_polar_bitmap8_lan50 --candidate aligned_polar_bitmap8_lan_int4 --seeds 413,414,415,416 --alpha 0.1 --output results/gpu_nibble_pairs.json
& $gpu scripts/summarize_study.py --pattern "gpu_nibble_*.jsonl" --baseline aligned_polar_bitmap8_lan_int4 --candidate aligned_polar_delta4 --seeds 413,414,415,416 --alpha 0.1 --output results/gpu_cloud_pairs.json
& $gpu scripts/summarize_study.py --pattern gpu_delta4_confirm.jsonl --baseline aligned_polar --seeds 417,418,419,420 --alpha 0.1 --output results/gpu_delta4_pairs.json
& $gpu scripts/summarize_study.py --pattern gpu_delta4_confirm.jsonl --baseline aligned_polar_bitmap8_lan_int4 --candidate aligned_polar_delta4 --seeds 417,418,419,420 --alpha 0.1 --output results/gpu_delta4_down.json
& $gpu scripts/summarize_study.py --pattern "gpu_delta4_*.jsonl" --baseline aligned_polar_model4 --candidate aligned_polar_delta4 --seeds 417,418,419,420 --alpha 0.1 --output results/gpu_delta4_target.json
```

### 改变客户端数据划分

复用 417–420 的初始模型、设备速度与验证集，只把 α 从 0.1 改为 1.0。划分统计可从 `load_federated_dataset` 返回的 `client_class_dist` 和 `client_train` 复核。每个种子先对 24 台设备的最高类别占比取均值，再计算这 24 个样本数的总体标准差。两个指标分别在种子间等权平均。

```powershell
& $gpu scripts/dev_study.py --device cuda --deterministic --phase gpu_heterogeneity --methods aligned_polar aligned_polar_delta4 --alpha 1.0 --seeds 417,418,419,420 --jobs 1
& $gpu scripts/check_schedule.py --pattern gpu_heterogeneity.jsonl
& $gpu scripts/summarize_study.py --pattern gpu_heterogeneity.jsonl --baseline aligned_polar --candidate aligned_polar_delta4 --alpha 1.0 --seeds 417,418,419,420 --output results/gpu_heterogeneity_pairs.json
```

### 端边并发与回传带宽

使用同一份 180 秒配置，α=0.1。复用上节的 `gpu_delta4_confirm.jsonl` 和 `gpu_nibble_cloud.jsonl`，用 `--pattern` 同时指定各组输入。配对时保证同种子、同配置。单任务模式复用当前 Python 进程，`--jobs` 大于 1 时仍用独立进程。

先观察 417、419 上的网关更新，再只补跑延后放大的另外六次训练。

```powershell
& $gpu scripts/dev_study.py --device cuda --deterministic --phase gpu_width --methods flexible_delta4 parallel_delta4 parallel_delta4_long --seeds 417,419 --jobs 1
& $gpu scripts/dev_study.py --device cuda --deterministic --phase gpu_width_edge --methods deferred_delta4 uplink_scale_delta4 --seeds 417,419 --jobs 1
& $gpu scripts/dev_study.py --device cuda --deterministic --phase gpu_scale_check --methods uplink_scale_delta4 --seeds 413,414,415,416,418,420 --jobs 1
& $gpu scripts/check_schedule.py --pattern "gpu_width*.jsonl"
& $gpu scripts/summarize_study.py --pattern gpu_delta4_confirm.jsonl "gpu_width*.jsonl" --baseline aligned_polar_delta4 --seeds 417,419 --alpha 0.1 --output results/gpu_width_pairs.json
& $gpu scripts/summarize_study.py --pattern "gpu_width*.jsonl" --baseline deferred_delta4 --candidate parallel_delta4 --seeds 417,419 --alpha 0.1 --output results/gpu_parallel_pairs.json
& $gpu scripts/check_schedule.py --pattern gpu_scale_check.jsonl
& $gpu scripts/summarize_study.py --pattern gpu_nibble_cloud.jsonl gpu_delta4_confirm.jsonl gpu_scale_check.jsonl --baseline aligned_polar_delta4 --candidate uplink_scale_delta4 --seeds 413,414,415,416,418,420 --alpha 0.1 --output results/gpu_scale_pairs.json
```

改变共享回传上下行带宽，单位为 Mbps。先用 417–420 隔离网络影响，再用 421–424 复核并单独检验增量放大的位置。两个网络条件的日志分开汇总。

```powershell
& $gpu scripts/dev_study.py --device cuda --deterministic --phase gpu_wan_slow --wan-mbps 1 2 --methods aligned_polar aligned_polar_delta4 --seeds 417,418,419,420 --jobs 1
& $gpu scripts/dev_study.py --device cuda --deterministic --phase gpu_wan_confirm --wan-mbps 1 2 --methods aligned_polar aligned_polar_delta4 uplink_scale_delta4 --seeds 421,422,423,424 --jobs 1
& $gpu scripts/check_schedule.py --pattern gpu_wan_slow.jsonl
& $gpu scripts/summarize_study.py --pattern gpu_wan_slow.jsonl --baseline aligned_polar --candidate aligned_polar_delta4 --seeds 417,418,419,420 --alpha 0.1 --output results/gpu_wan_pairs.json
& $gpu scripts/check_schedule.py --pattern gpu_wan_confirm.jsonl
& $gpu scripts/summarize_study.py --pattern gpu_wan_confirm.jsonl --baseline aligned_polar --seeds 421,422,423,424 --alpha 0.1 --output results/gpu_wan_confirm_pairs.json
& $gpu scripts/summarize_study.py --pattern gpu_wan_confirm.jsonl --baseline aligned_polar_delta4 --candidate uplink_scale_delta4 --seeds 421,422,423,424 --alpha 0.1 --output results/gpu_wan_scale_pairs.json
```

### 分站时钟与异步更新

417、419 用于初筛。分块量化前出现非有限值时，日志记录失败并继续下一个种子。失败不计入得分。425–428 比较四站同步、两站固定减半和两站按版本降权。

```powershell
& $gpu scripts/dev_study.py --device cuda --deterministic --phase gpu_events --methods uplink_scale_delta4 edge_buffer4 edge_buffer2 --seeds 417,419 --jobs 1
& $gpu scripts/dev_study.py --device cuda --deterministic --phase gpu_arrival --methods edge_async edge_buffer2_decay edge_async_decay --seeds 417,419 --jobs 1
& $gpu scripts/dev_study.py --device cuda --deterministic --phase gpu_buffer_check --methods edge_buffer4 edge_buffer2_half edge_buffer2_decay --seeds 425,426,427,428 --jobs 1
& $gpu scripts/dev_study.py --device cuda --deterministic --phase gpu_buffer_switch --methods edge_sync_then_buffer --seeds 425,426,427,428 --jobs 1
& $gpu scripts/check_schedule.py --pattern gpu_events.jsonl
& $gpu scripts/check_schedule.py --pattern gpu_arrival.jsonl
& $gpu scripts/summarize_study.py --pattern gpu_events.jsonl gpu_arrival.jsonl --baseline edge_buffer2 --candidate edge_buffer2_decay --seeds 417,419 --alpha 0.1 --output results/gpu_arrival_pairs.json
& $gpu scripts/check_schedule.py --pattern gpu_buffer_check.jsonl
& $gpu scripts/summarize_study.py --pattern gpu_buffer_check.jsonl --baseline edge_buffer4 --seeds 425,426,427,428 --alpha 0.1 --output results/gpu_buffer_pairs.json
& $gpu scripts/summarize_study.py --pattern gpu_buffer_check.jsonl --baseline edge_buffer2_half --candidate edge_buffer2_decay --seeds 425,426,427,428 --alpha 0.1 --output results/gpu_buffer_gain.json
& $gpu scripts/check_schedule.py --pattern gpu_buffer_switch.jsonl
& $gpu scripts/summarize_study.py --pattern "gpu_buffer_*.jsonl" --baseline edge_buffer4 --candidate edge_sync_then_buffer --seeds 425,426,427,428 --alpha 0.1 --output results/gpu_switch_pairs.json
& $gpu scripts/dev_study.py --device cuda --deterministic --phase gpu_timed_ema --methods edge_buffer2_ema edge_buffer4_ema --seeds 425,426,427,428 --jobs 1
& $gpu scripts/check_schedule.py --pattern gpu_timed_ema.jsonl
foreach ($base in "edge_buffer4", "edge_buffer2_decay", "edge_buffer4_ema") {
    & $gpu scripts/summarize_study.py --pattern gpu_buffer_check.jsonl gpu_timed_ema.jsonl --baseline $base --output "results/gpu_timed_$base.json"
}
& .venv/Scripts/python.exe scripts/plot_convergence.py
```

### 等工作量和云端输出平滑

[固定训练步数与通信量](evaluation.md#固定训练步数与通信量)采用下列两组开发种子。`--reports` 只用于分站时钟，须能组成完整的缓冲组，等次数模式还须覆盖整轮四站。先按报告进度退火，单独用 `--keep-clock-decay` 复核原时钟下的排序。

```powershell
$study = @("scripts/dev_study.py", "--device", "cuda", "--deterministic", "--jobs", "1")
$first = "425,426,427,428"
$second = "429,430,431,432"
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

回放检查每次云更新、版本差、步幅和尾批。配对汇总的 `same_steps_and_bytes` 比较最后一次更新的原始步数、LAN 和 WAN 字节数。先核验两种平滑组各自与原训练轨迹一致，再以平滑过的四站同步为参照比较两种调度方案。

```powershell
foreach ($n in 560, 480) {
    $pattern = "gpu_equal${n}*.jsonl"
    & $gpu scripts/check_schedule.py --pattern $pattern
    foreach ($base in "edge_buffer4", "edge_buffer2_decay", "edge_buffer4_ema") {
        & $gpu scripts/summarize_study.py --pattern $pattern --baseline $base --output "results/gpu_equal${n}_$base.json"
    }
}
& $gpu scripts/check_schedule.py --pattern gpu_clock560.jsonl
& $gpu scripts/summarize_study.py --pattern gpu_clock560.jsonl --baseline edge_buffer4 --output results/gpu_clock560_pairs.json
```

弱回传复核换用 433–436，保持两种预测模型的平滑规则相同。

```powershell
& $gpu scripts/dev_study.py --device cuda --deterministic --phase gpu_weak392 --wan-mbps 1 2 --reports 392 --methods edge_buffer4_ema edge_buffer2_ema --seeds 433,434,435,436 --jobs 1
& $gpu scripts/check_schedule.py --pattern gpu_weak392.jsonl
& $gpu scripts/summarize_study.py --pattern gpu_weak392.jsonl --baseline edge_buffer4_ema --candidate edge_buffer2_ema --seeds 433,434,435,436 --alpha 0.1 --output results/gpu_weak392_pairs.json
```

### 异质性与聚合方式

使用上一节的 `$study`、`$second` 和 `gpu_equal480_ema.jsonl`。后者也是 α=0.1 参照。同名种子对应不同划分时分别配对，避免把多个条件当作独立种子。

```powershell
$compare = @("--reports", "480", "--methods", "edge_buffer4_ema", "edge_buffer2_ema", "--seeds", $second)
& $gpu @study @compare --phase gpu_alpha03_480 --alpha 0.3
& $gpu @study @compare --phase gpu_alpha10_480 --alpha 1
& $gpu @study @compare --phase gpu_quantity480 --partition quantity
& $gpu @study @compare --phase gpu_iid480 --partition iid
foreach ($phase in "gpu_alpha03_480", "gpu_alpha10_480", "gpu_quantity480", "gpu_iid480") {
    & $gpu scripts/check_schedule.py --pattern "$phase.jsonl"
    & $gpu scripts/summarize_study.py --pattern "$phase.jsonl" --baseline edge_buffer4_ema --output "results/${phase}_pairs.json"
}
& $gpu @study --phase gpu_arrivals480 --reports 480 --methods edge_async_quarter edge_async_ema edge_buffer2_half_ema --seeds $second
& $gpu @study --phase gpu_scale480 --reports 480 --methods edge_async_scaled edge_buffer2_scaled --seeds $second
& $gpu @study --phase gpu_prior480 --reports 480 --methods edge_prior_sqrt edge_prior edge_batch_mass --seeds $second
& $gpu @study --phase gpu_fade480 --reports 480 --methods edge_prior_decay --seeds $second
foreach ($phase in "gpu_arrivals480", "gpu_scale480", "gpu_prior480", "gpu_fade480") {
    & $gpu scripts/check_schedule.py --pattern "$phase.jsonl"
    & $gpu scripts/summarize_study.py --pattern gpu_equal480_ema.jsonl "$phase.jsonl" --baseline edge_buffer2_ema --output "results/${phase}_pairs.json"
}
```

### 终端差分和三值传输

同样使用上一节的种子和命令前缀。每组只与相同条件下的对应方法配对。按报告数限制时，位宽实验保持步数一致，`same_steps_and_bytes` 会在传输量变化时返回 false。

```powershell
& $gpu @study --phase gpu_lan4_480 --reports 480 --methods edge_lan4 edge_lan4_model --seeds $second
& $gpu @study --phase gpu_lan4_560 --reports 560 --methods edge_lan4 --seeds $first
& $gpu @study --phase gpu_ternary480 --reports 480 --methods edge_ternary_down edge_ternary_up edge_ternary_lan edge_ternary --seeds $second
& $gpu @study --phase gpu_ef480 --reports 480 --methods edge_ternary_lan_ef edge_ternary_ef --seeds $second
& $gpu @study --phase gpu_timed437 --methods fedavg edge_buffer4_ema edge_buffer2_ema edge_lan4 --seeds 437,438,439,440
foreach ($phase in "gpu_lan4_480", "gpu_lan4_560", "gpu_ternary480", "gpu_ef480", "gpu_timed437") {
    & $gpu scripts/check_schedule.py --pattern "$phase.jsonl"
}
& $gpu scripts/summarize_study.py --pattern gpu_lan4_480.jsonl gpu_ternary480.jsonl gpu_ef480.jsonl --baseline edge_lan4 --output results/gpu_lowbit_pairs.json
```

### 强化直连与下行位宽

```powershell
& $gpu @study --phase gpu_direct437 --methods direct_polar4 direct_polar4_full --seeds 437,438,439,440
& $gpu @study --phase gpu_direct2_437 --methods direct_ternary_down --seeds 437,438,439,440
& $gpu @study --phase gpu_links480 --reports 480 --methods edge_ternary_links --seeds $second
& $gpu @study --phase gpu_links437 --methods edge_ternary_down edge_ternary_links edge_ternary --seeds 437,438,439,440
& $gpu @study --phase gpu_mixed480 --reports 480 --methods edge_ternary_mixed edge_ternary_int3 --seeds $second
foreach ($phase in "gpu_direct437", "gpu_direct2_437", "gpu_links437", "gpu_links480", "gpu_mixed480") {
    & $gpu scripts/check_schedule.py --pattern "$phase.jsonl"
}
& $gpu scripts/summarize_study.py --pattern gpu_links480.jsonl gpu_mixed480.jsonl --baseline edge_ternary_links --output results/gpu_mixed_pairs.json
& $gpu scripts/summarize_study.py --pattern gpu_direct437.jsonl gpu_direct2_437.jsonl gpu_timed437.jsonl gpu_links437.jsonl --baseline direct_ternary_down --output results/gpu_direct_pairs.json
```

### 逐次更新与输出平滑

```powershell
$dense = @("--every-update", "--cuda-curve", "--seeds", "437,438,439,440")
& $gpu @study @dense --phase gpu_dense437 --methods direct_polar4 edge_lan4 edge_ternary_links direct_ternary_down
& $gpu @study @dense --phase gpu_smooth437 --methods edge_links_ema8 edge_lan4_ema8 direct_ternary_ema8
& $gpu scripts/check_schedule.py --pattern gpu_dense437.jsonl
& $gpu scripts/check_schedule.py --pattern gpu_smooth437.jsonl
& $gpu scripts/summarize_study.py --pattern gpu_dense437.jsonl gpu_smooth437.jsonl --baseline direct_ternary_down --output results/gpu_dense_pairs.json
& $cpu scripts/plot_thresholds.py
& $gpu @study @dense --phase gpu_cache437 --methods edge_cache_half edge_cache_full
& $gpu scripts/check_schedule.py --pattern gpu_cache437.jsonl
& $gpu scripts/summarize_study.py --pattern gpu_smooth437.jsonl gpu_cache437.jsonl --baseline edge_links_ema8 --output results/gpu_cache_pairs.json
```

### 同一总流量上限

使用异步实验的 `$study` 和 `$second`。哈希表右侧为一份站点报告消耗的 LAN + WAN 总字节。两份为一次更新，在开工前将 100 MiB 换算为可完整完成的报告数。各组的 `report_budget` 不同，独立回放并按种子比较终点。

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
    & $gpu scripts/check_schedule.py --pattern "gpu_cap100_$n.jsonl"
}
```

### 本地训练长度和矩阵上传

```powershell
& $gpu @study @dense --phase gpu_visit437 --methods edge_visit4 edge_visit8 edge_visit10
& $gpu scripts/check_schedule.py --pattern gpu_visit437.jsonl
& $gpu scripts/summarize_study.py --pattern gpu_visit437.jsonl --baseline edge_visit4 --output results/gpu_visit_pairs.json
& $gpu scripts/profile_uploads.py
& $gpu @study @dense --phase gpu_rank437 --methods edge_rank8 direct_rank8 edge_rank4 direct_rank4
& $gpu scripts/check_schedule.py --pattern gpu_rank437.jsonl
& $gpu @study @dense --phase gpu_slow437 --wan-mbps 1 2 --methods direct_ternary_ema8 direct_rank8 edge_links_ema8 edge_rank8
& $gpu scripts/check_schedule.py --pattern gpu_slow437.jsonl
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
foreach ($phase in "gpu_rankef437", "gpu_early437", "gpu_slowearly437", "gpu_directef437", "gpu_slowdirectef437") {
    & $gpu scripts/check_schedule.py --pattern "$phase.jsonl"
}
& $gpu scripts/summarize_study.py --pattern gpu_rank437.jsonl gpu_rankef437.jsonl gpu_early437.jsonl gpu_directef437.jsonl --baseline edge_rank8_ef --output results/gpu_early_pairs.json
& $gpu scripts/summarize_study.py --pattern gpu_slow437.jsonl gpu_slowearly437.jsonl gpu_slowdirectef437.jsonl --baseline edge_rank8_ef --output results/gpu_slowearly_pairs.json
& $gpu @study --every-update --cuda-curve --phase gpu_early536 --reports 536 --wan-mbps 1 2 --methods edge_rank8_ef edge_eager_rank8 --seeds 437,438,439,440,442
& $gpu scripts/check_schedule.py --pattern gpu_early536.jsonl
```

## 测试与历史复现

开发种子默认为 1–4，扩展时避开[配置](../configs/default.yaml)中的保留种子。冻结方法后，对每个入选方法运行 `run.py --split test`，不指定 `--seeds` 时自动使用 301–305。测试入口只评价最终模型。

12k 历史结果保留原来的两套运行环境、脚本和参数，按[云端方向与调度分支](https://github.com/EternalZCL/zzr-edgefl-client-selection/blob/a5a55ce/docs/reproduction.md)和[低精度传输与尾段平均分支](https://github.com/EternalZCL/zzr-edgefl-client-selection/blob/3d0e10d/docs/reproduction.md)对应的提交复现。新框架变更了消息计费和 FP16 广播起点，仅改回训练样本数不能复原旧实验。
