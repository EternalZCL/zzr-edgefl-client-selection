# 环境与复现命令 (`docs/reproduction.md`)

## 1. 运行环境

- 依赖管理：`uv` + Python `>=3.10,<3.14` + PyTorch CPU 版（训练默认使用 4 CPU 线程）。
- 模拟预算与通信量由共享账本计费。真实等待耗时（`wall_seconds`）受机器和并发负载影响；跨设备的浮点结果应实际核对后再比较。
- 数据集：首次运行自动下载 Fashion-MNIST 到 `data/fashion_mnist/`（已被 `.gitignore` 忽略）。

```powershell
# 安装依赖（默认安装 PyTorch CPU 版本）
uv sync --locked --default-index https://mirrors.aliyun.com/pypi/simple/
```

## 2. 常用命令

```powershell
# 运行核心记账与隔离单测
uv run --locked --default-index https://mirrors.aliyun.com/pypi/simple/ python -m unittest discover -s tests -v

# 运行全部基线与起步赛道的探路实验（Dev Val, seeds=1,2）
uv run --locked --default-index https://mirrors.aliyun.com/pypi/simple/ python scripts/pathfind.py

# 单独运行指定方法（开发迭代默认使用 val 与 seeds 1,2）
uv run --locked --default-index https://mirrors.aliyun.com/pypi/simple/ python scripts/run.py --method track_a_hierfl --seeds 1,2 --split val

# 覆盖异构度或时间预算做敏感性核验
uv run --locked --default-index https://mirrors.aliyun.com/pypi/simple/ python scripts/run.py --method combined --alpha 0.3 --budget 180 --seeds 1,2 --split val

# 按需生成对比曲线（默认输出到 results/figures/）
uv run --locked --default-index https://mirrors.aliyun.com/pypi/simple/ python scripts/plot.py --input results/pathfind.jsonl
```

## 3. 可用 `--method` 列表

- 基线：`centralized`、`local_only`、`fedavg`、`fedprox`、`scaffold`
- 赛道：`track_a_hierfl`、`track_b_compression`、`track_c_antidrift`、`combined`
- 已发布的开发对照为 `combined_short_decay`，原 `combined` 默认行为不变。
- 压缩方案 `short_compact`、`short_compact_cycle`、`compact_aligned`、`compact_flexible` 分别采用普通抽样、每周期随机遍历、按速度配对后共同换序和等用时的随机配对。其余机制消融由开发入口提供。

## 4. 关键配置项（`configs/default.yaml`）

- `dataset.dirichlet_alpha`：默认 `0.1`（强 Non-IID 主条件），敏感性核验建议加测 `0.3` / `1.0`。
- `system.time_budget_s`：默认 `180.0`（模拟秒）。
- `seeds.dev` / `seeds.test`：默认开发 `[1, 2]`，原配置的测试种子为 `[101, 102, 103]`。团队已在同一官方测试集上使用这三枚和 201–205，`dev_study.py` 排除这两组。后续独立评估应另行设计和登记。

## 5. 本轮机制开发研究与固定候选

本地 Windows 环境：Intel Core Ultra 5 338H、Python 3.11.17、PyTorch 2.15.0+cpu、NumPy 2.4.6，算法运行固定 4 CPU 线程。锁文件的通用依赖来自阿里云镜像，显式指定该镜像以避免重新解析并改写锁文件；下述命令使用已有 `.venv`。

```powershell
uv run --locked --default-index https://mirrors.aliyun.com/pypi/simple/ python scripts/dev_study.py --phase diagnosis --methods combined combined_no_momentum combined_cycle fedavg --seeds 1,2

# 第 2 轮：完整 int8 上传及无动量消融
uv run --locked --default-index https://mirrors.aliyun.com/pypi/simple/ python scripts/dev_study.py --phase fidelity --methods combined_dense8 combined_dense8_no_momentum --seeds 1,2

# 第 3 轮：固定候选后的新增开发种子，可分别在两个终端执行
uv run --locked --default-index https://mirrors.aliyun.com/pypi/simple/ python scripts/dev_study.py --phase replication --methods combined combined_dense8 --seeds 3,4 --output results/zzr_stability_replication_34.jsonl
uv run --locked --default-index https://mirrors.aliyun.com/pypi/simple/ python scripts/dev_study.py --phase replication --methods combined combined_dense8 --seeds 5,6 --output results/zzr_stability_replication_56.jsonl

# 延伸方向：固定最后四分之一预算内的云模型参数平均
uv run --locked --default-index https://mirrors.aliyun.com/pypi/simple/ python scripts/dev_study.py --phase averaging --methods combined_tail_average --seeds 1,2 --output results/zzr_stability_averaging.jsonl

# 冻结平均窗口后的新开发种子（两组并行）
uv run --locked --default-index https://mirrors.aliyun.com/pypi/simple/ python scripts/dev_study.py --phase averaging_replication --methods combined combined_tail_average --seeds 7,8 --output results/zzr_stability_averaging_78.jsonl
uv run --locked --default-index https://mirrors.aliyun.com/pypi/simple/ python scripts/dev_study.py --phase averaging_replication --methods combined combined_tail_average --seeds 9,10 --output results/zzr_stability_averaging_910.jsonl

# 汇总完整记录并核对配对计算/通信与训练诊断
uv run --locked --default-index https://mirrors.aliyun.com/pypi/simple/ python scripts/summarize_study.py

# 云端步幅退火：前半程不变，后半程线性减小
uv run --locked --default-index https://mirrors.aliyun.com/pypi/simple/ python scripts/dev_study.py --phase step_decay --methods combined_step_decay --seeds 1,2 --output results/zzr_stability_step_decay.jsonl

# 计算时间匹配、退火配合与短步数对照（可分两组并行）
uv run --locked --default-index https://mirrors.aliyun.com/pypi/simple/ python scripts/dev_study.py --phase compute_policy --methods combined_matched_time combined_matched_decay combined_short_decay --seeds 1 --output results/zzr_stability_compute_1.jsonl
uv run --locked --default-index https://mirrors.aliyun.com/pypi/simple/ python scripts/dev_study.py --phase compute_policy --methods combined_matched_time combined_matched_decay combined_short_decay --seeds 2 --output results/zzr_stability_compute_2.jsonl

# 两项机制消融：去掉后段退火，或去掉短步数的更新补偿
uv run --locked --default-index https://mirrors.aliyun.com/pypi/simple/ python scripts/dev_study.py --phase short_ablation --methods combined_short combined_short_unnormalized --seeds 1 --output results/zzr_stability_short_ablation_1.jsonl
uv run --locked --default-index https://mirrors.aliyun.com/pypi/simple/ python scripts/dev_study.py --phase short_ablation --methods combined_short combined_short_unnormalized --seeds 2 --output results/zzr_stability_short_ablation_2.jsonl

# 固定短步数候选的新开发种子，同时比较两种强对照
uv run --locked --default-index https://mirrors.aliyun.com/pypi/simple/ python scripts/dev_study.py --phase short_replication --methods combined_tail_average combined_short combined_short_decay --seeds 11,12 --output results/zzr_stability_short_replication_1112.jsonl
uv run --locked --default-index https://mirrors.aliyun.com/pypi/simple/ python scripts/dev_study.py --phase short_replication --methods combined_tail_average combined_short combined_short_decay --seeds 13,14 --output results/zzr_stability_short_replication_1314.jsonl

# 完整保留 seed 14 回退后，一次性补充四个新开发种子，不调参
uv run --locked --default-index https://mirrors.aliyun.com/pypi/simple/ python scripts/dev_study.py --phase short_extension --methods combined_short combined_short_decay --seeds 15,16 --output results/zzr_stability_short_extension_1516.jsonl
uv run --locked --default-index https://mirrors.aliyun.com/pypi/simple/ python scripts/dev_study.py --phase short_extension --methods combined_short combined_short_decay --seeds 17,18 --output results/zzr_stability_short_extension_1718.jsonl

# 换用本轮更强的简单对照汇总配对差值
uv run --locked --default-index https://mirrors.aliyun.com/pypi/simple/ python scripts/summarize_study.py --baseline combined_short --output results/zzr_stability_vs_short.json

# 也比较末段平均：alpha=0.3 下它是均值更高的对照
uv run --locked --default-index https://mirrors.aliyun.com/pypi/simple/ python scripts/summarize_study.py --baseline combined_tail_average --output results/zzr_stability_vs_average.json

# 固定候选的异构度敏感性：分别重跑简单基线和两个强对照
uv run --locked --default-index https://mirrors.aliyun.com/pypi/simple/ python scripts/dev_study.py --phase sensitivity --methods fedavg combined_tail_average combined_short combined_short_decay --seeds 1,2 --alpha 0.3 --output results/zzr_stability_alpha03.jsonl
uv run --locked --default-index https://mirrors.aliyun.com/pypi/simple/ python scripts/dev_study.py --phase sensitivity --methods fedavg combined_tail_average combined_short combined_short_decay --seeds 1,2 --alpha 1.0 --output results/zzr_stability_alpha10.jsonl
```

该入口只运行 `val`，拒绝保留的测试种子和未提交的实验代码。默认将完整记录追加到 `results/zzr_stability.jsonl`，不会覆盖已有记录；每条带完整配置、方法参数覆盖、提交号、运行命令、环境及机制曲线。开发扩展种子与结论见研究/评测文档。

新增开发种子分两组并行，每组固定 4 线程并写各自日志；实际等待时间受并发和机器负载影响，不据此宣称算法计算加速。所有主比较都由共享账本按 180 模拟秒计费。

以上命令在项目根目录执行。完整复现应使用新的结果文件名（例如 `--output results/repro_case.jsonl`），并通过汇总脚本的 `--pattern "repro_*.jsonl"` 选择同一批次；脚本拒绝重复的“方法/alpha/seed”组合，避免将重复运行误当作更多独立种子。

每条记录的 `source_commit` 对应实际训练时已提交的版本；各阶段提交号见评测文档。汇总脚本新增的 `posthoc_last_quarter_curve_std` 是对既有曲线的事后统计：135s 后记录点的种子内总体标准差，再对配对种子取平均，不涉及重新训练或挑选最优检查点。

标准入口可用 `scripts/run.py --method combined_short_decay --seeds 1,2 --split val`，需保存提交号和完整研究元数据时优先使用 `scripts/dev_study.py`。

## 6. 12 月 12 日的参与调度和传输研究

沿用第 5 节环境。在项目根目录、实验代码已提交的状态下执行。下方将相同命令按种子合并为 PowerShell 循环。正式记录中每个种子单独写文件，两个种子可在不同终端运行。同名 JSONL 使用追加模式，重跑时请改用空的输出文件名及对应的汇总模式。

```powershell
$uvArgs = @("run", "--locked", "--default-index", "https://mirrors.aliyun.com/pypi/simple/", "python", "-u")
foreach ($seed in 1,2) {
    uv @uvArgs scripts/dev_study.py --phase coverage --methods short_cycle short_parallel --seeds $seed --alpha 0.1 --output "results/zzr_parallel_coverage_$seed.jsonl"
    uv @uvArgs scripts/dev_study.py --phase anchor --methods short_deferred --seeds $seed --alpha 0.1 --output "results/zzr_parallel_anchor_$seed.jsonl"
    uv @uvArgs scripts/dev_study.py --phase transport --methods short_compact_cycle short_compact --seeds $seed --alpha 0.1 --output "results/zzr_parallel_transport_$seed.jsonl"
    uv @uvArgs scripts/dev_study.py --phase rounding --methods short_rounded_cycle --seeds $seed --alpha 0.1 --output "results/zzr_parallel_rounding_$seed.jsonl"
}
uv @uvArgs scripts/summarize_study.py --pattern "zzr_parallel_*.jsonl" --baseline short_cycle --candidate short_deferred --alpha 0.1 --seeds 1,2 --output results/zzr_parallel_defer_vs_cycle.json
uv @uvArgs scripts/summarize_study.py --pattern "zzr_parallel_*.jsonl" --baseline short_deferred --candidate short_parallel --alpha 0.1 --seeds 1,2 --output results/zzr_parallel_parallel_vs_deferred.json
uv @uvArgs scripts/summarize_study.py --pattern "zzr_parallel_*.jsonl" --baseline short_cycle --candidate short_rounded_cycle --alpha 0.1 --seeds 1,2 --output results/zzr_parallel_rounding_cost.json
uv @uvArgs scripts/summarize_study.py --pattern "zzr_parallel_*.jsonl" --baseline short_rounded_cycle --candidate short_compact_cycle --alpha 0.1 --seeds 1,2 --output results/zzr_parallel_airtime.json
```

前两行基准沿用已有同环境的 FedAvg 与短步数退火。若本机没有对应日志，可执行下列命令补齐种子 1、2。已保留第 5 节完整结果时，直接用 `--pattern "zzr_*.jsonl"` 选入历史记录，避免重复计数。

```powershell
uv @uvArgs scripts/dev_study.py --phase reference --methods fedavg combined_short_decay --seeds 1,2 --alpha 0.1 --output results/zzr_parallel_reference.jsonl
```

**冻结复验**。在提交 `4fede00` 上运行，种子与初筛不重叠，两条训练命令可在各自设置好 `$uvArgs` 的两个终端分别执行。汇总时指定全部六个种子，若指定的配对不完整，脚本会报错。`all_paired` 与 `new_development_seeds` 在本次过滤后指同一组六对数据，不应累计。

```powershell
uv @uvArgs scripts/dev_study.py --phase frozen_factorial --methods combined_short_decay short_cycle short_compact short_compact_cycle --seeds 19,21,23 --alpha 0.1 --output results/zzr_parallel_replication_odd.jsonl
uv @uvArgs scripts/dev_study.py --phase frozen_factorial --methods combined_short_decay short_cycle short_compact short_compact_cycle --seeds 20,22,24 --alpha 0.1 --output results/zzr_parallel_replication_even.jsonl

$pairs = @(
    @("short_compact", "short_compact_cycle"),
    @("combined_short_decay", "short_compact"),
    @("combined_short_decay", "short_compact_cycle"),
    @("combined_short_decay", "short_cycle"),
    @("short_cycle", "short_compact"),
    @("short_cycle", "short_compact_cycle")
)
foreach ($pair in $pairs) {
    $base, $candidate = $pair
    uv @uvArgs scripts/summarize_study.py --pattern "zzr_parallel_replication_*.jsonl" --baseline $base --candidate $candidate --alpha 0.1 --seeds 19,20,21,22,23,24 --output "results/zzr_parallel_${candidate}_vs_$base.json"
}
uv @uvArgs scripts/plot_transport.py --output results/figures/zzr-transport-first.png
```

图中每格均为相同开发种子下两种方法的终点得分之差乘以 100。图和配对汇总直接读取复验的两个 JSONL 文件，不读取数据集。绘图脚本需要能显示中文的字体，本机使用微软雅黑。

**第二批只复验 int8 下的遍历增量**。在 `f01d025` 登记并运行。与 `4fede00` 相比，算法、训练入口、默认配置和账本代码相同。先仅汇总种子 25–30，再用 19–30 做合并描述。最终图将两批结果分行展示，第二批没有重跑 FP32。用当前提交的汇总和绘图脚本读取两批日志。

```powershell
uv @uvArgs scripts/dev_study.py --phase sampling_replication --methods short_compact short_compact_cycle --seeds 25,27,29 --alpha 0.1 --output results/zzr_parallel_sampling_odd.jsonl
uv @uvArgs scripts/dev_study.py --phase sampling_replication --methods short_compact short_compact_cycle --seeds 26,28,30 --alpha 0.1 --output results/zzr_parallel_sampling_even.jsonl
uv @uvArgs scripts/summarize_study.py --pattern "zzr_parallel_sampling_*.jsonl" --baseline short_compact --candidate short_compact_cycle --alpha 0.1 --seeds 25,26,27,28,29,30 --output results/zzr_parallel_sampling_only.json
uv @uvArgs scripts/summarize_study.py --pattern "zzr_parallel_*.jsonl" --baseline short_compact --candidate short_compact_cycle --alpha 0.1 --seeds 19,20,21,22,23,24,25,26,27,28,29,30 --output results/zzr_parallel_sampling_pooled.json
uv @uvArgs scripts/plot_transport.py --pattern "zzr_parallel_*.jsonl" --repeat-seeds 25,26,27,28,29,30 --output docs/figures/zzr-transport.png
```

## 7. 12 月 22 日的异构度复验和批次调度

沿用第 5 节锁定环境。每次正式记录前提交算法与配置。实验记录包含命令、种子、版本、参数、计费和轨迹。以下命令从项目根目录运行，训练结果会追加到指定文件。已有完整日志时可以直接做汇总。再次训练时请为整批换用新的输出目录或文件前缀，并调整汇总匹配模式，以免将相同的配对重复计入。

**第一轮**在 `7bd2680` 启动。每个异构度的四对结果单独汇总。

```powershell
$uvArgs = @("run", "--locked", "--default-index", "https://mirrors.aliyun.com/pypi/simple/", "python", "-u")
uv @uvArgs scripts/dev_study.py --phase compact_sensitivity --methods combined_short_decay short_compact --seeds 31,32,33,34 --alpha 0.3 --output results/zzr_scope_alpha03.jsonl
uv @uvArgs scripts/dev_study.py --phase compact_sensitivity --methods combined_short_decay short_compact --seeds 31,32,33,34 --alpha 1.0 --output results/zzr_scope_alpha10.jsonl
uv @uvArgs scripts/summarize_study.py --pattern "zzr_scope_alpha*.jsonl" --baseline combined_short_decay --candidate short_compact --alpha 0.3 --seeds 31,32,33,34 --output results/zzr_scope_a03.json
uv @uvArgs scripts/summarize_study.py --pattern "zzr_scope_alpha*.jsonl" --baseline combined_short_decay --candidate short_compact --alpha 1.0 --seeds 31,32,33,34 --output results/zzr_scope_a10.json
```

**第二轮**使用 `bbfb560`。初筛沿用第 6 节的 `zzr_parallel_transport_1.jsonl` 和 `zzr_parallel_transport_2.jsonl` 两个对照文件。若尚无这些历史日志，先用第 6 节中的 `--phase transport` 两种子命令生成。旧记录的回放诊断还需要第 6 节的两批复验日志。

```powershell
uv @uvArgs scripts/check_schedule.py --pattern "zzr_parallel_*.jsonl" --methods short_compact short_compact_cycle
foreach ($seed in 1,2) {
    uv @uvArgs scripts/dev_study.py --phase pair_timing --methods compact_aligned compact_flexible compact_local_pairs --seeds $seed --alpha 0.1 --output "results/zzr_scope_screen_$seed.jsonl"
}
foreach ($base in "short_compact","short_compact_cycle","compact_local_pairs","compact_aligned") {
    foreach ($candidate in "compact_aligned","compact_flexible") {
        if ($candidate -eq $base) { continue }
        uv @uvArgs scripts/summarize_study.py --pattern "zzr_*.jsonl" --baseline $base --candidate $candidate --alpha 0.1 --seeds 1,2 --output "results/zzr_scope_${candidate}_vs_$base.json"
    }
}
uv @uvArgs scripts/check_schedule.py --pattern "zzr_scope_screen_*.jsonl"
```

**第三轮**使用 `35ab36b` 冻结的五种调度。按奇偶种子分开写入两个文件。下面两条训练命令可以并行执行，每个进程固定使用 4 个 CPU 线程。训练完成后用本分支最新的汇总与绘图脚本读取结果。

```powershell
uv @uvArgs scripts/dev_study.py --phase schedule_replication --methods short_compact short_compact_cycle compact_local_pairs compact_aligned compact_flexible --seeds 35,37,39 --alpha 0.1 --output results/zzr_scope_paired_odd.jsonl
uv @uvArgs scripts/dev_study.py --phase schedule_replication --methods short_compact short_compact_cycle compact_local_pairs compact_aligned compact_flexible --seeds 36,38,40 --alpha 0.1 --output results/zzr_scope_paired_even.jsonl

$methods = @("short_compact", "short_compact_cycle", "compact_local_pairs", "compact_aligned", "compact_flexible")
for ($i = 0; $i -lt $methods.Count - 1; $i++) {
    $base = $methods[$i]
    for ($j = $i + 1; $j -lt $methods.Count; $j++) {
        $candidate = $methods[$j]
        uv @uvArgs scripts/summarize_study.py --pattern "zzr_scope_paired_*.jsonl" --baseline $base --candidate $candidate --alpha 0.1 --seeds 35,36,37,38,39,40 --output "results/zzr_scope_paired_${candidate}_vs_$base.json"
    }
}
uv @uvArgs scripts/check_schedule.py --pattern "zzr_scope_paired_*.jsonl"
```

汇总包含所有两两比较，方向为列表中后一个方法减前一个。主比较是 `compact_flexible` 减 `short_compact`。第三轮种子 35、36 的普通抽样运行跨过系统待机，原始 `wall_seconds` 保留待机时间。模拟时间取自共享账本，复现时不需要模拟待机。

**共同换序补充复验**在 `b1d4ea1` 登记，运行提交为 `9081b48`。和 `35ab36b` 的算法、训练入口、评测配置完全相同。先单独汇总第二批，再列出合并后的描述性差值。联合图需要第一轮和第三轮两批的原始记录，以种子 35 的首个云周期演示设备换序。

```powershell
uv @uvArgs scripts/dev_study.py --phase aligned_replication --methods short_compact short_compact_cycle compact_aligned --seeds 41,43,45 --alpha 0.1 --output results/zzr_scope_aligned_odd.jsonl
uv @uvArgs scripts/dev_study.py --phase aligned_replication --methods short_compact short_compact_cycle compact_aligned --seeds 42,44,46 --alpha 0.1 --output results/zzr_scope_aligned_even.jsonl
foreach ($base in "short_compact","short_compact_cycle") {
    uv @uvArgs scripts/summarize_study.py --pattern "zzr_scope_aligned_*.jsonl" --baseline $base --candidate compact_aligned --alpha 0.1 --seeds 41,42,43,44,45,46 --output "results/zzr_scope_repeat_vs_$base.json"
    uv @uvArgs scripts/summarize_study.py --pattern "zzr_scope_*.jsonl" --baseline $base --candidate compact_aligned --alpha 0.1 --seeds 35,36,37,38,39,40,41,42,43,44,45,46 --output "results/zzr_scope_pooled_vs_$base.json"
}
uv @uvArgs scripts/check_schedule.py --pattern "zzr_scope_aligned_*.jsonl"
uv @uvArgs scripts/plot_schedule.py --pattern "zzr_scope_*.jsonl" --output docs/figures/zzr-scheduling.png
```

## 8. 速度调度稳定性

沿用第 7 节的环境、日志追加规则与两个并行进程的配置。以下在仓库根目录执行，先保证第 7 节种子 35–46 的 `zzr_scope_paired_*.jsonl` 和 `zzr_scope_aligned_*.jsonl` 可用。若只重做新种子复验，可跳过历史诊断和初筛。所有新增训练仅评分 `val`。完整日志留在本地，汇总命令遇到缺失或重复配对会报错。

**历史回放及两项初筛。** 回放最初在 `d4b06ce` 登记，样本权重干预为 `13afbc9`，全局分批为 `766e00d`。以下命令假定历史日志可用，且本节的输出文件尚不存在。首次实跑暂停时已写出 6 条全局分批与消融记录。暂停期间两个进程退出，`shuffled_slots` 的 43、44 没有写出终点，之后在 `607ff3b` 从头补跑这两项。两次提交之间算法、入口与配置相同。中断尝试不计入完成数。

```powershell
$uvArgs = @("run", "--locked", "--default-index", "https://mirrors.aliyun.com/pypi/simple/", "python", "-u")
uv @uvArgs scripts/diagnose_pairs.py
uv @uvArgs scripts/dev_study.py --phase mass --methods aligned_mass cycle_mass --seeds 41,43 --alpha 0.1 --output results/zzr_speed_mass_odd.jsonl
uv @uvArgs scripts/dev_study.py --phase mass --methods aligned_mass cycle_mass --seeds 42,44 --alpha 0.1 --output results/zzr_speed_mass_even.jsonl
uv @uvArgs scripts/dev_study.py --phase slots --methods speed_batches shuffled_slots --seeds 41,43 --alpha 0.1 --output results/zzr_speed_slots_odd.jsonl
uv @uvArgs scripts/dev_study.py --phase slots --methods speed_batches shuffled_slots --seeds 42,44 --alpha 0.1 --output results/zzr_speed_slots_even.jsonl
uv @uvArgs scripts/summarize_study.py --pattern "zzr_*.jsonl" --baseline compact_aligned --candidate aligned_mass --alpha 0.1 --seeds 41,42,43,44 --output results/zzr_speed_aligned_mass.json
uv @uvArgs scripts/summarize_study.py --pattern "zzr_*.jsonl" --baseline short_compact_cycle --candidate cycle_mass --alpha 0.1 --seeds 41,42,43,44 --output results/zzr_speed_cycle_mass.json
foreach ($base in "short_compact","short_compact_cycle","compact_aligned","shuffled_slots") {
    uv @uvArgs scripts/summarize_study.py --pattern "zzr_*.jsonl" --baseline $base --candidate speed_batches --alpha 0.1 --seeds 41,42,43,44 --output "results/zzr_speed_slots_vs_$base.json"
}
```

原机补跑命令仅用于说明日志来源。若上述初筛已完整执行，请跳过这两行，以免生成重复配对。

```powershell
uv @uvArgs scripts/dev_study.py --phase slots --methods shuffled_slots --seeds 43 --alpha 0.1 --output results/zzr_speed_slots_resume_odd.jsonl
uv @uvArgs scripts/dev_study.py --phase slots --methods shuffled_slots --seeds 44 --alpha 0.1 --output results/zzr_speed_slots_resume_even.jsonl
```

**固定 12 个新开发种子。** 登记和运行提交均为 `607ff3b`。下列两条训练命令可分别在两个 PowerShell 终端执行。分组按同一配置的静态速度表计算。只要有一个边缘少了任意一档设备，就归入缺档组。以全局分批为候选，逐种子计算它与对照的差值。

```powershell
$uvArgs = @("run", "--locked", "--default-index", "https://mirrors.aliyun.com/pypi/simple/", "python", "-u")
uv @uvArgs scripts/dev_study.py --phase replicate --methods short_compact short_compact_cycle compact_aligned speed_batches shuffled_slots --seeds 47,49,51,53,55,57 --alpha 0.1 --output results/zzr_speed_replicate_odd.jsonl
uv @uvArgs scripts/dev_study.py --phase replicate --methods short_compact short_compact_cycle compact_aligned speed_batches shuffled_slots --seeds 48,50,52,54,56,58 --alpha 0.1 --output results/zzr_speed_replicate_even.jsonl

# 完整训练结束后执行。先回放实际预算，再汇总配对结果。
uv @uvArgs scripts/check_schedule.py --pattern "zzr_speed_replicate_*.jsonl"
$groups = @{
    replica = "47,48,49,50,51,52,53,54,55,56,57,58"
    missing = "47,53,54,56,57,58"
    complete = "48,49,50,51,52,55"
}
foreach ($group in $groups.Keys) {
    foreach ($base in "short_compact_cycle","short_compact","compact_aligned","shuffled_slots") {
        uv @uvArgs scripts/summarize_study.py --pattern "zzr_speed_replicate_*.jsonl" --baseline $base --candidate speed_batches --alpha 0.1 --seeds $groups[$group] --output "results/zzr_speed_${group}_vs_$base.json"
    }
}
uv @uvArgs scripts/plot_speed.py
```

结果取 JSON 中的 `all_paired` 组。`paired_deltas` 顺序与 `seeds` 一致，`paired_delta_without_best` 去掉该对照下最高的一个配对差再求平均。差值与区间乘 100 为百分点。后处理脚本用本分支当前版本，训练固定在上述提交的算法。作图从原始日志重算，默认输出 `docs/figures/zzr-speed-stability.png`。

**补充解释。** 在看到种子 47、48 方向相反后，把第一轮的离线权重回放拓展到可空闲的边缘。`diagnose_pairs.py` 的 `--seeds` 为含首尾的区间。看过前四组后追加旧配对的两项比较，另列剩余八组。补充分析不改变主候选和稳定性判据。

```powershell
uv @uvArgs scripts/diagnose_pairs.py --pattern "zzr_speed_replicate_*.jsonl" --methods short_compact_cycle speed_batches --seeds 47 58 --output results/zzr_speed_weights.json
foreach ($base in "short_compact_cycle","short_compact") {
    uv @uvArgs scripts/summarize_study.py --pattern "zzr_speed_replicate_*.jsonl" --baseline $base --candidate compact_aligned --alpha 0.1 --seeds 47,48,49,50,51,52,53,54,55,56,57,58 --output "results/zzr_speed_old_vs_$base.json"
    uv @uvArgs scripts/summarize_study.py --pattern "zzr_speed_replicate_*.jsonl" --baseline $base --candidate compact_aligned --alpha 0.1 --seeds 51,52,53,54,55,56,57,58 --output "results/zzr_speed_remaining_vs_$base.json"
}
```

## 9. 以原速度配对为强对照

保持第 8 节环境与开发入口。以下命令在仓库根目录运行，训练按行追加，已有对应日志时跳过训练。初筛复用第 8 节同一环境下 `607ff3b` 的原速度配对日志。没有历史日志时，在空白结果目录先按第 8 节生成所需基线。后续新种子复验重新训练对照。

第一轮运行提交 `68eada5`。开发日志中的 `delta_velocity_cosine` 在本次动量更新前计算。诊断按云同步的实际时刻分组，取左开右闭区间，忽略没有历史方向的第一轮。

```powershell
$uvArgs = @("run", "--locked", "--default-index", "https://mirrors.aliyun.com/pypi/simple/", "python", "-u")
uv @uvArgs scripts/dev_study.py --phase paths --methods aligned_raw_anchor aligned_nesterov --seeds 47,49 --alpha 0.1 --output results/zzr_gain_paths_odd.jsonl
uv @uvArgs scripts/dev_study.py --phase paths --methods aligned_raw_anchor aligned_nesterov --seeds 48,50 --alpha 0.1 --output results/zzr_gain_paths_even.jsonl
foreach ($method in "aligned_raw_anchor","aligned_nesterov") {
    uv @uvArgs scripts/summarize_study.py --pattern "zzr_*.jsonl" --baseline compact_aligned --candidate $method --alpha 0.1 --seeds 47,48,49,50 --output "results/zzr_gain_paths_$method.json"
}
```

第二轮运行提交 `240f872`，以同一主对照检验两种层内变换。

```powershell
uv @uvArgs scripts/dev_study.py --phase matrix --methods aligned_polar aligned_root --seeds 47,49 --alpha 0.1 --output results/zzr_gain_matrix_odd.jsonl
uv @uvArgs scripts/dev_study.py --phase matrix --methods aligned_polar aligned_root --seeds 48,50 --alpha 0.1 --output results/zzr_gain_matrix_even.jsonl
foreach ($method in "aligned_polar","aligned_root") {
    uv @uvArgs scripts/summarize_study.py --pattern "zzr_*.jsonl" --baseline compact_aligned --candidate $method --alpha 0.1 --seeds 47,48,49,50 --output "results/zzr_gain_matrix_$method.json"
}
```

### 复验方向变换与速度调度

训练提交 `dfdc755`。复验可单独运行，不需要旧对照。沿用上文的 `$uvArgs`，奇偶两条命令各跑一次，每个进程各 4 线程。每组固定先执行主对照，再执行方向拉齐和四项对照。主比较在 59–70 全部完成后计算。

```powershell
uv @uvArgs scripts/dev_study.py --phase replication --methods compact_aligned aligned_polar aligned_root aligned_raw_anchor short_compact_cycle cycle_polar --seeds 59,61,63,65,67,69 --alpha 0.1 --output results/zzr_gain_replication_odd.jsonl
uv @uvArgs scripts/dev_study.py --phase replication --methods compact_aligned aligned_polar aligned_root aligned_raw_anchor short_compact_cycle cycle_polar --seeds 60,62,64,66,68,70 --alpha 0.1 --output results/zzr_gain_replication_even.jsonl
```

在含最新汇总脚本的分支上读取已有日志。下列第一对为主比较，其余是解释机制的对照。每次读取明确指定方法和种子，缺少完整配对或有重复终点时会报错。汇总文件中的 `paired_delta` 为原单位，展示为百分点时乘 100。使用 `all_paired` 一项即可，`new_development_seeds` 剔除 1、2 后在这里是同一组。

```powershell
$pairs = @(
    "compact_aligned aligned_polar"
    "compact_aligned aligned_root"
    "compact_aligned aligned_raw_anchor"
    "aligned_root aligned_polar"
    "aligned_raw_anchor aligned_polar"
    "short_compact_cycle cycle_polar"
    "short_compact_cycle compact_aligned"
    "cycle_polar aligned_polar"
    "short_compact_cycle aligned_polar"
)
foreach ($pair in $pairs) {
    $base, $method = $pair.Split(" ")
    uv @uvArgs scripts/summarize_study.py --pattern "zzr_gain_replication_*.jsonl" --baseline $base --candidate $method --alpha 0.1 --seeds 59,60,61,62,63,64,65,66,67,68,69,70 --output "results/zzr_gain_cmp_59_70_0.1_${base}_vs_$method.json"
}
uv @uvArgs scripts/check_schedule.py --pattern "zzr_gain_*.jsonl"
uv @uvArgs scripts/plot_directions.py
```

包含变换的比较额外输出 `direction_diagnostics`。能量份额按同步平均，耗时先在每次训练内累加，再按种子平均。时间余量检验按账本定位首次达到 170 秒的已评分同步，取该点候选减对照终点，另把该次训练全部方向变换的实测耗时加到该点时刻，主分数和模拟时钟不变。早期没有变换计时的记录只给能量和范数。

### 复核较均匀的客户端数据分布

按 `dfdc755` 登记的方案，在 `2926104` 启动。两次提交之间只改分析脚本和复现说明。两档在同样的 71–76 上各比较两种方法，分别汇总。每次只改协议已有的 `--alpha` 选项，保持训练池和验证集不变。

```powershell
uv @uvArgs scripts/dev_study.py --phase scope03 --methods compact_aligned aligned_polar --seeds 71,73,75 --alpha 0.3 --output results/zzr_gain_scope03_odd.jsonl
uv @uvArgs scripts/dev_study.py --phase scope03 --methods compact_aligned aligned_polar --seeds 72,74,76 --alpha 0.3 --output results/zzr_gain_scope03_even.jsonl
uv @uvArgs scripts/dev_study.py --phase scope10 --methods compact_aligned aligned_polar --seeds 71,73,75 --alpha 1 --output results/zzr_gain_scope10_odd.jsonl
uv @uvArgs scripts/dev_study.py --phase scope10 --methods compact_aligned aligned_polar --seeds 72,74,76 --alpha 1 --output results/zzr_gain_scope10_even.jsonl
uv @uvArgs scripts/summarize_study.py --pattern "zzr_gain_scope03_*.jsonl" --baseline compact_aligned --candidate aligned_polar --seeds 71,72,73,74,75,76 --alpha 0.3 --output results/zzr_gain_cmp_71_76_0.3_compact_aligned_vs_aligned_polar.json
uv @uvArgs scripts/summarize_study.py --pattern "zzr_gain_scope10_*.jsonl" --baseline compact_aligned --candidate aligned_polar --seeds 71,72,73,74,75,76 --alpha 1 --output results/zzr_gain_cmp_71_76_1_compact_aligned_vs_aligned_polar.json
uv @uvArgs scripts/check_schedule.py --pattern "zzr_gain_*.jsonl"
```

各阶段按输出文件名区分。旧研究中也有名为 `replication` 的阶段，复验只读 `zzr_gain_replication_*.jsonl`。源提交、参数、种子、环境、账本、曲线和复现命令保存在每条本地 JSONL 中，原始大日志不纳入 Git。评分均来自 `val`。

### 关闭诊断后检查公开入口

额外复现种子 59，单列检查，不计入配对检验。直接调用 `scripts/run.py` 注册的两种方法，用默认配置各训练一次。允许时间戳和墙钟时间不同，其余字段逐一核对，包含评分曲线和最终账本。沿用本节开头的 `$uvArgs`。

```powershell
$replay = @'
import json
import subprocess
import sys
from pathlib import Path
from scripts.run import ALL_METHODS, load_config, run_experiment

method = sys.argv[1]
seed = 59
path = Path("results/zzr_gain_replication_odd.jsonl")
rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
[reference] = [r for r in rows if r["seed"] == seed and r["method"] == method]
cfg = load_config("configs/default.yaml")
assert reference["config"] == cfg and reference["split"] == "val"
revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
run = run_experiment(method, ALL_METHODS[method], cfg, seed, split="val", log_path=None)
different = [k for k in run if k not in ("timestamp", "wall_seconds") and run[k] != reference[k]]
report = dict(source_commit=revision, reference_commit=reference["source_commit"], config=cfg,
              command=f"$replay | uv @uvArgs - {method}",
              method_kwargs=ALL_METHODS[method].keywords, run=run, differences=different)
Path(f"results/zzr_gain_replay_{method}_59.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(method, run["macro_f1"], len(run["curve"]), run["wall_seconds"], different)
assert not different
'@
$replay | uv @uvArgs - compact_aligned
$replay | uv @uvArgs - aligned_polar
```

## 10. 四位传输的 12k 历史筛选

本节仅适用于原 12k 协议，使用 `42b9f89` 启动训练。独立工作树用 `UV_PROJECT_ENVIRONMENT` 指向既有锁定环境，数据目录复用本机缓存。每次只启动一个四线程研究进程。并行的另一工作树也有训练负载。若复用现有环境，先确认锁文件与环境一致。已有日志时跳过训练行。

```powershell
$uvArgs = @("run", "--locked", "--no-sync", "--default-index", "https://mirrors.aliyun.com/pypi/simple/", "python", "-u")
uv @uvArgs scripts/dev_study.py --phase factorial --methods polar_up4 polar_down4 polar_wan4 --seeds 59,60,61,62 --alpha 0.1 --output results/zzr_wire_factorial.jsonl
uv @uvArgs scripts/check_schedule.py --pattern "zzr_wire_factorial.jsonl"
foreach ($method in "polar_up4","polar_down4","polar_wan4") {
    uv @uvArgs scripts/summarize_study.py --pattern "zzr_*.jsonl" --baseline aligned_polar --candidate $method --alpha 0.1 --seeds 59,60,61,62 --output "results/zzr_wire_aligned_polar_vs_$method.json"
}
```

汇总要求同一结果目录内存在第 9 节中 `dfdc755` 的 `aligned_polar` 原始记录，每组恰好一条。旧工作树只从原目录两份 `zzr_gain_replication_*.jsonl` 复用这四条记录，无需重新训练。共享计费和训练池变更后，按新协议重新比较所有方案，不能拼接两套成绩。
