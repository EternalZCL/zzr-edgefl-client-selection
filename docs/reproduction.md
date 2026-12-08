# 环境与复现命令 (`docs/reproduction.md`)

## 1. 运行环境

- 依赖管理：`uv` + Python `>=3.10,<3.14` + PyTorch CPU 版（训练默认使用 4 CPU 线程）。
- 跨设备一致性：模拟时间预算与通信量由公式确定性计费，不同电脑/负载仅影响真实等待耗时（`wall_seconds`），不影响模拟轮数、通信字节与评测分数。
- 数据集：首次运行自动下载 Fashion-MNIST 到 `data/fashion_mnist/`（已被 `.gitignore` 忽略）。

```powershell
# 安装依赖（默认安装 PyTorch CPU 版本）
uv sync --locked --default-index https://mirrors.aliyun.com/pypi/simple/
```

## 2. 常用命令

```powershell
# 运行核心记账与隔离单测
uv run python -m unittest discover -s tests -v

# 运行全部基线与起步赛道的探路实验（Dev Val, seeds=1,2）
uv run python scripts/pathfind.py

# 单独运行指定方法（开发迭代默认使用 val 与 seeds 1,2）
uv run python scripts/run.py --method track_a_hierfl --seeds 1,2 --split val

# 覆盖异构度或时间预算做敏感性核验
uv run python scripts/run.py --method combined --alpha 0.3 --budget 180 --seeds 1,2 --split val

# 算法冻结后的最终测试集验收（seeds=101,102,103）
uv run python scripts/run.py --method combined --seeds 101,102,103 --split test

# 按需生成对比曲线（默认输出到 results/figures/）
uv run python scripts/plot.py --input results/pathfind.jsonl
```

## 3. 可用 `--method` 列表

- 基线：`centralized`、`local_only`、`fedavg`、`fedprox`、`scaffold`
- 赛道：`track_a_hierfl`、`track_b_compression`、`track_c_antidrift`、`combined`

## 4. 关键配置项（`configs/default.yaml`）

- `dataset.dirichlet_alpha`：默认 `0.1`（强 Non-IID 主条件），敏感性核验建议加测 `0.3` / `1.0`。
- `system.time_budget_s`：默认 `180.0`（模拟秒）。
- `seeds.dev` / `seeds.test`：开发 `[1, 2]`，最终测试 `[101, 102, 103]`。

## 5. 覆盖与动量开发研究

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

# 固定候选的异构度敏感性：分别重跑简单基线和两个强对照
uv run --locked --default-index https://mirrors.aliyun.com/pypi/simple/ python scripts/dev_study.py --phase sensitivity --methods fedavg combined_tail_average combined_short combined_short_decay --seeds 1,2 --alpha 0.3 --output results/zzr_stability_alpha03.jsonl
uv run --locked --default-index https://mirrors.aliyun.com/pypi/simple/ python scripts/dev_study.py --phase sensitivity --methods fedavg combined_tail_average combined_short combined_short_decay --seeds 1,2 --alpha 1.0 --output results/zzr_stability_alpha10.jsonl
```

该入口只运行 `val`，拒绝保留的测试种子和未提交的实验代码。默认将完整记录追加到 `results/zzr_stability.jsonl`，不会覆盖已有记录；每条带完整配置、方法参数覆盖、提交号、运行命令、环境及机制曲线。开发扩展种子与结论见研究/评测文档。

新增开发种子分两组并行，每组固定 4 线程并写各自日志；实际等待时间受并发和机器负载影响，不据此宣称算法计算加速。所有主比较都由共享账本按 180 模拟秒计费。
