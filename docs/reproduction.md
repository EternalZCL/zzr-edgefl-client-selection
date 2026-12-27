# 环境与复现

查看[评测结果](evaluation.md)无需安装环境。持有原始日志时可[直接复核团队主表](#replay)或[复核后续实验](#zzr55)。从头运行时，在仓库根目录打开 PowerShell，选择 CPU 或 GPU。数据、环境和日志均不随 Git 分发。

## CPU

默认使用 CPU。本机已有 `.venv`，新机器先执行 `uv sync --locked --default-index https://mirrors.aliyun.com/pypi/simple/`。

```powershell
$cpu = ".venv/Scripts/python.exe"
& $cpu scripts/run.py --method aligned_polar --seeds 1 --budget 12 --no-log
```

首次训练自动下载 Fashion-MNIST 训练文件至 `data/fashion_mnist/`。以上命令用 12 模拟秒检查流程，只在验证集评分，不写日志。去掉 `--budget 12` 即使用[默认配置](../configs/default.yaml)的完整预算。单元测试用 `& $cpu -m unittest discover -s tests -v`。

主表环境为 Windows 11、i9-14900HX（24 核、32 线程）、32 GiB、Python 3.12.11、PyTorch 2.15.0+cpu、NumPy 2.5.5。每个进程最多 4 个 PyTorch CPU 线程，首批 4 个进程，补充实验 2 个进程。

## GPU

**可选加速**　单次运行、配对对照和整组实验都支持 `--device cuda`。团队原 GPU 实例可复用 `results/cuda-env`，也可将 `$gpu` 指向其他已装好依赖的 CUDA 版 PyTorch 解释器。用同一解释器改传 `--device cpu` 可对照设备差异。

<details>
<summary>尚无可用环境时，按团队原实例的版本新建独立 CUDA 环境</summary>

```powershell
uv venv --python 3.13 results/cuda-env
uv pip install --python results/cuda-env/Scripts/python.exe --torch-backend cu130 --default-index https://mirrors.aliyun.com/pypi/simple/ "torch==2.13.0+cu130" "numpy==2.5.5" "scikit-learn==1.9.0" "pyyaml==6.0.5"
```

团队 GPU 复核使用 uv 0.12.5、Python 3.13.7 和 RTX 4080 Laptop GPU（12 GiB）。缓存完整时可给安装命令加 `--offline`。项目锁文件指定 CPU 版 PyTorch，因此直接调用独立解释器运行 CUDA。

</details>

```powershell
$gpu = "results/cuda-env/Scripts/python.exe"
& $gpu -c "import torch; print(torch.__version__, torch.cuda.get_device_name())"
& $gpu scripts/run.py --device cuda --method aligned_polar --seeds 1 --budget 12 --no-log
```

GPU 加速本地训练，聚合、编解码和评测仍用 CPU。CUDA Graph 要求每端至少有一个完整 batch，默认最少 40 张、batch 32。模拟预算和通信计费规则不变，浮点差异可能影响分数。正式对照在同一设备和环境下运行，[跨设备实测](evaluation.md#团队主表的设备和复现检查)单独报告。测速先预热，再固定方法、种子和预算，批量测速另计启动开销和并发负载。

<a name="replay"></a>

## 已有日志，直接复核主表

团队首批 17 种方法和追加的三批同步对照分别存放。下面的命令读取两份日志，重算 18 种方法的汇总、九组配对差异和交互效应，回放融合方法的通信账本，并在 `results/` 生成图。无需训练。

```powershell
$cpu = ".venv/Scripts/python.exe"
& $cpu scripts/pathfind.py --summarize results/team_val.jsonl results/team_val_k3.jsonl
& $cpu scripts/check_schedule.py --pattern "team_val*.jsonl"
& $cpu scripts/plot_team.py --output results/team-combinations.png
```

## 从头训练整组实验

按[方法表](../scripts/pathfind.py)和开发种子 1–4 运行 72 次，一批即可覆盖完整主表。下列命令二选一。批量入口要求实验代码与配置已提交，记录版本、参数和运行环境，每次训练完成即写盘。重复运行时换一个未使用的日志名，复核命令也使用相同文件名。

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

<a id="zzr-final"></a>

## 从仓库直接复核最终方案

在仓库根目录使用锁定的 CPU 环境。下面这条命令只读[逐种子表](zzr-validation.csv)，无需训练数据、模型、原始日志或其他分支。终端会按 α 列出 89–100 这批种子上每种方法的平均 Macro-F1、通信量和训练步数，打印下行转发版对三组参照的配对均差、95% 配对 t 区间及胜出数，并生成 `results/zzr-final.png`。

```powershell
uv run --locked --default-index https://mirrors.aliyun.com/pypi/simple/ python scripts/plot_final.py
```

表内 `role=study` 的 380 行参与相应阶段的统计，`role=verification` 的 8 行仅核验复跑。阶段名 `repeat` 是 77–88 的新种子复验，属于前者。只在同一 α、同一方法对、相同种子间相减。流量字段 `lan_mb`、`wan_mb` 和 `total_mb` 沿用日志名称，单位均为 MiB。`total_time_s` 是模拟时间，`wall_seconds` 是包含待机影响的实机原始耗时。缺失值留空。完整训练曲线和诊断日志留在本地。

每行的 `source_commit` 和 `phase` 对应下文的训练版本和命令。最终方案 `polar_speed_relay` 和团队基线 `aligned_polar` 在 α=0.1 对应 [`cost`](#节流与排班复验)，在 α=0.3 对应 [`alpha03`](#类别分布复核)。有完整原始日志时，可按[离线复核步骤](#离线复核整体效果)重建 CSV 和逐次账单。

<a id="zzr55"></a>

## zzr 的 55k 续研

Windows 11，Intel Core Ultra 5 338H，Python 3.11.17、PyTorch 2.15.0+cpu、NumPy 2.4.6。沿用锁定的 `.venv` 和训练文件，每个进程最多 4 个 PyTorch 线程。两条路线在两棵工作树各用一个进程，复核时将对应的 `zzr55_*.jsonl` 放在同一个 `results/` 目录。实耗受并发、机器负载影响。已有日志时跳过训练行，避免覆盖，重跑时使用干净的输出目录或新文件名。

先在 `2403929` 运行本机主对照。边缘消融使用 `89f133b`，四位边云筛选使用 `48f78fd`，FedAvg 复核使用 `c4db349`。联合比较和余下三组参照同为 `f304b37`。也可直接在包含这些方法的后续版本运行，保留日志中的实际提交号。下列开发实验使用同一批种子 1–4，主对照只运行一次。

```powershell
$uvArgs = @("run", "--locked", "--default-index", "https://mirrors.aliyun.com/pypi/simple/", "python", "-u")
uv @uvArgs scripts/dev_study.py --device cpu --phase anchor --methods aligned_polar --seeds 1,2,3,4 --alpha 0.1 --jobs 1 --output results/zzr55_anchor.jsonl
uv @uvArgs scripts/dev_study.py --device cpu --phase edges --methods polar_raw polar_raw_mass polar_common_sum polar_common --seeds 1,2,3,4 --alpha 0.1 --jobs 1 --output results/zzr55_edges.jsonl
uv @uvArgs scripts/dev_study.py --device cpu --phase wire --methods polar_up4 polar_wan4 polar_down4 polar_up4_frame --seeds 1,2,3,4 --alpha 0.1 --jobs 1 --output results/zzr55_wire.jsonl
uv @uvArgs scripts/dev_study.py --device cpu --phase plain --methods fedavg --seeds 1,2,3,4 --alpha 0.1 --jobs 1 --output results/zzr55_plain.jsonl
uv @uvArgs scripts/dev_study.py --device cpu --phase joint --methods polar_wan4_frame polar_raw_wan4 polar_common_wan4 polar_speed_wan4 --seeds 1,2,3,4 --alpha 0.1 --jobs 1 --output results/zzr55_joint.jsonl
uv @uvArgs scripts/dev_study.py --device cpu --phase refs --methods scaffold lan16_polar_tailavg compact_aligned --seeds 1,2,3,4 --alpha 0.1 --jobs 1 --output results/zzr55_refs.jsonl
```

收齐上述日志后回放融合方法的逐次计费。对新种子另指定相应范围。脚本对显式指定的方法和种子要求成对完整，缺失或重复会报错。

```powershell
uv @uvArgs scripts/check_schedule.py --pattern "zzr55_*.jsonl"
foreach ($pair in "aligned_polar polar_raw", "aligned_polar polar_up4_frame", "polar_up4_frame polar_up4", "aligned_polar polar_wan4_frame", "polar_wan4_frame polar_wan4", "polar_common_wan4 polar_speed_wan4") {
    $base, $candidate = $pair.Split(" ")
    uv @uvArgs scripts/summarize_study.py --pattern "zzr55_*.jsonl" --baseline $base --candidate $candidate --alpha 0.1 --seeds 1,2,3,4 --output "results/zzr55_${base}_vs_${candidate}.json"
}
```

### 新种子复验与机制消融

两批训练均使用 `8fd5ac3` 的代码和默认配置。沿用上文的 `$uvArgs`，两个 CPU 进程并行，一批结束后执行下一批。复核和绘图使用含分析脚本的后续提交。只要已有对应日志就可以跳过前两行。

```powershell
uv @uvArgs scripts/dev_study.py --device cpu --phase repeat --methods aligned_polar polar_wan4 polar_raw_wan4 polar_common_wan4 polar_speed_wan4 --seeds 77,78,79,80,81,82,83,84,85,86,87,88 --alpha 0.1 --jobs 2 --output results/zzr55_repeat.jsonl
uv @uvArgs scripts/dev_study.py --device cpu --phase mechanism --methods polar_common_sum polar_common_wan4_frame polar_wan4_frame polar_up4_frame polar_mask4_frame --seeds 77,78,79,80,81,82,83,84,85,86,87,88 --alpha 0.1 --jobs 2 --output results/zzr55_mechanism.jsonl
uv @uvArgs scripts/check_schedule.py --pattern "zzr55_*.jsonl"
uv @uvArgs scripts/plot_wan_study.py --pattern "zzr55_*.jsonl" --output results/zzr55_effects.png --summary results/zzr55_effects.json
```

图和 JSON 使用种子 77–88 的完整配对。JSON 中的 `versus_baseline` 包含四项相对主对照的比较、Holm 校正结果和预设阈值检查。`steps` 是沿图中路径逐项相减的结果，按种子核对总和。`fixed_frame` 与 `interaction` 分别为固定帧长的对照和交互差。回放脚本只读日志，逐次重建端边和边云账单。直接连接云端的 FedAvg、FedProx、SCAFFOLD 按各自的抽样种子、模型和控制变量大小重建最终账单。

### 待机后复核

在 `79e6f97` 单独复跑，训练代码和 `8fd5ac3` 一致。核对原始日志时忽略 `phase`、提交号、命令、启动时间、时间戳和各级实耗字段。复核文件与统计输入分开命名，不并入主比较。

```powershell
uv @uvArgs scripts/dev_study.py --device cpu --phase verify_speed --methods polar_speed_wan4 --seeds 83,84 --alpha 0.1 --jobs 2 --output results/verify55_speed.jsonl
uv @uvArgs scripts/dev_study.py --device cpu --phase verify_frame --methods polar_common_wan4_frame --seeds 79,80 --alpha 0.1 --jobs 2 --output results/verify55_frame.jsonl
uv @uvArgs scripts/check_schedule.py --pattern "verify55_*.jsonl"
```

### 端边节流筛选

仍在 CPU、α=0.1 和种子 1–4 上比较，复用 `joint` 中的速度组合。首行训练在 `f42b8b9`，随后的核验及补充对照在 `f53c9c0`。单独的 `verify55_codec.jsonl` 只用于核对编码实现。

```powershell
uv @uvArgs scripts/dev_study.py --device cpu --phase lan --methods polar_speed_relay polar_speed_lanup4 polar_speed_lan4 polar_speed_lan4_frame --seeds 1,2,3,4 --alpha 0.1 --jobs 2 --output results/zzr55_lan.jsonl
uv @uvArgs scripts/dev_study.py --device cpu --phase verify_codec --methods polar_speed_lan4 --seeds 1,2,3,4 --alpha 0.1 --jobs 2 --output results/verify55_codec.jsonl
uv @uvArgs scripts/dev_study.py --device cpu --phase refine --methods polar_speed_lan4_ef polar_speed_relay_frame --seeds 1,2,3,4 --alpha 0.1 --jobs 2 --output results/zzr55_refine.jsonl
uv @uvArgs scripts/check_schedule.py --pattern "zzr55_*.jsonl"
uv @uvArgs scripts/summarize_study.py --pattern "zzr55_*.jsonl" --baseline polar_speed_wan4 --candidate polar_speed_lan4_frame --alpha 0.1 --seeds 1,2,3,4 --output results/zzr55_lan_equal.json
uv @uvArgs scripts/summarize_study.py --pattern "zzr55_*.jsonl" --baseline polar_speed_lan4_frame --candidate polar_speed_lan4 --alpha 0.1 --seeds 1,2,3,4 --output results/zzr55_lan_short.json
```

`mean_int4_wall_s` 包含两级四位消息和尾批，`mean_lan4_wall_s` 单列其中端边部分。`max_early_time_plus_matrix_and_int4_s` 为首次跨过 170 秒的同步时刻加上全次相关实耗的组内最大值。

### 节流与排班复验

训练提交为 `91e9b5b`，沿用上文的 `$uvArgs`。依次运行两批，按 89–100 逐个种子比较。最后四行使用后续提交的分析脚本。持有全部日志时可直接从回放开始，若没有做单独复跑，去掉 `--repeat-pattern` 参数及其值。

```powershell
uv @uvArgs scripts/dev_study.py --device cpu --phase cost --methods aligned_polar polar_speed_lan4_ef polar_speed_wan4 polar_speed_relay --seeds 89,90,91,92,93,94,95,96,97,98,99,100 --alpha 0.1 --jobs 2 --output results/zzr55_cost.jsonl
uv @uvArgs scripts/dev_study.py --device cpu --phase costcontrols --methods polar_speed_lan4 polar_common_lan4_ef polar_common_wan4 polar_speed_lan4_ef_frame --seeds 89,90,91,92,93,94,95,96,97,98,99,100 --alpha 0.1 --jobs 2 --output results/zzr55_costcontrols.jsonl
uv @uvArgs scripts/check_schedule.py --pattern "zzr55_*.jsonl" --repeat-pattern "verify55_*.jsonl"
uv @uvArgs scripts/plot_efficiency.py --output results/zzr55_cost.png --summary results/zzr55_cost.json
uv @uvArgs scripts/summarize_study.py --pattern "zzr55_*.jsonl" --baseline aligned_polar --candidate polar_speed_wan4 --alpha 0.1 --seeds (77..100 -join ",") --output results/zzr55_speed_24.json
uv @uvArgs scripts/summarize_study.py --pattern "zzr55_*.jsonl" --baseline polar_common_wan4 --candidate polar_speed_wan4 --alpha 0.1 --seeds (77..100 -join ",") --output results/zzr55_schedule_24.json
```

两组输入的 `alpha`、方法名和种子对应时，回放工具逐字段核对重复记录，跳过阶段、提交号、启动和实耗信息。图表脚本分别输出预设目标检查、主比较、机制对照和描述性进度。进度统计取首次观测到 Macro-F1 ≥ 0.85 的检查点，不插值。某组含未达标种子时保留空值。最后两行分别汇总两批相同的整套方法和只换排班的效果。

### 类别分布复核

α=0.3 的训练命令来自 `4d106d2`，使用与 α=0.1 节流实验相同的 12 个开发种子。已有日志时跳过这条训练命令。

```powershell
uv @uvArgs scripts/dev_study.py --device cpu --phase alpha03 --methods aligned_polar polar_speed_lan4_ef polar_speed_wan4 polar_common_lan4_ef polar_common_wan4 polar_speed_relay --seeds 89,90,91,92,93,94,95,96,97,98,99,100 --alpha 0.3 --jobs 2 --output results/zzr55_alpha03.jsonl
```

### 离线复核整体效果

以下命令只读开发日志和固定版本的 `docs/validation.csv`，不训练、不取测试数据。需要本机的 `zzr55_*.jsonl`、单独的 `verify55_*.jsonl` 和 Git 对象 `f764aa05dd820ab6fe52b4bde0040719b1a559b0`。若本地分支历史中没有这个对象，可先用 `git fetch --no-tags origin zzw` 获取。总览图使用固定提交，不跟随分支后续变更。

```powershell
$uvArgs = @("run", "--locked", "--default-index", "https://mirrors.aliyun.com/pypi/simple/", "python")
uv @uvArgs scripts/check_schedule.py --pattern "zzr55_*.jsonl" --repeat-pattern "verify55_*.jsonl"
uv @uvArgs scripts/plot_final.py --export --csv results/zzr-validation.csv --output results/zzr-final.png
uv @uvArgs scripts/plot_efficiency.py --sensitivity 0.3 --output results/zzr55_cost.png --summary results/zzr55_scope.json
uv @uvArgs scripts/plot_overview.py --output results/validation-overview.png --summary results/validation-overview.json
uv @uvArgs scripts/summarize_study.py --pattern "zzr55_*.jsonl" --baseline aligned_polar --candidate polar_speed_lan4_ef --alpha 0.3 --seeds (89..98 -join ",") --output results/zzr55_scope_without_standby.json
```

`sensitivity` 中的每组对照检查相同种子在两种划分下的训练配置、同步时间、步数、覆盖数、退火、字节及环境。用训练划分规则重建各端类别计数，不读图像。先在每个种子内计算本组增幅，再用 α=0.3 的增幅减 α=0.1 的增幅。原计划另有 α=1.0，本阶段未运行。主比较保留两项原计划的 Bonferroni 上界，不填写第二项的值。使用 `--sensitivity all` 需要两组完整的新条件记录。

总览图中的本机对照取 77–100、77–88 或 89–100 的成对记录。另一组按 zzw 原始表的 `weak`、`work`、`cap` 和 `fast` 分组，各自计算同种子的分差与配对区间。`work` 另核对两种网关的步数和两级通信量。两个实现的输出不合并成一个样本。最后一行只用于查看主要比较排除两次待机后的结果。

## 只跑一组配对对照

下面示例用 GPU 比较两种方法在 α=0.3 下的表现，仅用于说明命令。单卡从一个进程开始。改用 CPU 时替换解释器并去掉 `--device cuda`。

```powershell
& $gpu scripts/dev_study.py --device cuda --phase scope03 --methods compact_aligned aligned_polar --seeds 5,6 --alpha 0.3 --jobs 1
& $gpu scripts/check_schedule.py --pattern scope03.jsonl
& $gpu scripts/summarize_study.py --pattern scope03.jsonl --baseline compact_aligned --candidate aligned_polar --seeds 5,6 --alpha 0.3 --output results/scope03_pairs.json
```

`dev_study.py` 逐轮记录诊断，只开放验证集。`run.py` 默认追加到 `results/experiments.jsonl`。两者共用[方法表](../tracks/__init__.py)，可用 `--help` 查看选项。

## 四位广域网增量筛选

只复核四位边云筛选时使用[上面命令](#zzr55)中的 `anchor` 和 `wire`，每组一个进程、4 线程。第二棵工作树用 `UV_PROJECT_ENVIRONMENT` 指向已同步的同一环境，在 `--locked` 后加 `--no-sync`，沿用相同的训练缓存。补帧对参照逐次检查计费和退火，补帧对紧凑版检查双方未退火时的更新诊断。

时间余量复核取每次训练首次达到 170 模拟秒的云同步时刻，加上该次全程 `mechanism_trace` 中 `matrix_wall_s` 和 `int4_wall_s` 的总和，再按方法取四个种子的最大值。四位编解码耗时按每次训练先求和、再跨种子求均值。用该检查点的分数与参照完整终点比较。

## 测试与历史复现

开发种子默认为 1–4，可增加新的开发种子。101–103、201–205 已用于旧协议测试，301–305 留给新协议。冻结方法后通过 `run.py --split test` 对每个入选方法运行同一组测试种子，不指定 `--seeds` 时自动使用配置中的测试组。测试入口只评价最终模型。

12k 历史结果保留原来的两套运行环境、脚本和参数，按[云端方向与调度分支](https://github.com/EternalZCL/zzr-edgefl-client-selection/blob/a5a55ce/docs/reproduction.md)和[低精度传输与尾段平均分支](https://github.com/EternalZCL/zzr-edgefl-client-selection/blob/3d0e10d/docs/reproduction.md)对应的提交复现。新框架变更了消息计费和 FP16 广播起点，仅改回训练样本数不能复原旧实验。
