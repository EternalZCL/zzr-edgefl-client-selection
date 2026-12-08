# 环境与复现命令 (`docs/reproduction.md`)

## 1. 运行环境

- 依赖管理：`uv` + Python `>=3.10,<3.14` + PyTorch CPU 版（训练默认使用 4 CPU 线程）。
- 跨设备一致性：模拟时间预算与通信量由公式确定性计费，不同电脑/负载仅影响真实等待耗时（`wall_seconds`），不影响模拟轮数、通信字节与评测分数。
- 数据集：首次运行自动下载 Fashion-MNIST 到 `data/fashion_mnist/`（已被 `.gitignore` 忽略）。

```powershell
# 安装依赖（默认安装 PyTorch CPU 版本）
uv tool run --from uv==0.12.23 uv sync --locked --python 3.11.17 --default-index https://mirrors.aliyun.com/pypi/simple/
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

## 5. ghj 的 Gemini 底座迭代

本轮继承2026-12-07进入main的重构提交`fce08d9`，依用户说明以zzw使用Gemini重构的云—边—端版本为起点。
旧HAPT研究保留在原分支/历史中，不将旧协议结果混入本轮比较。当前锁文件的普通包来自阿里云PyPI源，
运行时须同样指定该默认源，避免uv将默认源切换误认为锁文件需要更新。

本机实际环境为Windows、Ryzen 9 7940HX（16核32线程）、约16GB内存、Python 3.11.17、
PyTorch 2.15.0+cpu、NumPy 2.4.6、scikit-learn 1.9.1；每次训练4线程，最多同时运行两份进程。
真实耗时会受并行负载影响，本轮只比较相同锁定环境下的质量与模拟预算/字节，真实耗时不用于算法排名。
数据使用同一Fashion-MNIST官方gzip文件；本机使用TensorFlow公开镜像补充下载，并按官方MD5核对四文件。

```powershell
uv tool run --from uv==0.12.23 uv run --locked --default-index https://mirrors.aliyun.com/pypi/simple/ python scripts/iterate_ghj.py screen
uv tool run --from uv==0.12.23 uv run --locked --default-index https://mirrors.aliyun.com/pypi/simple/ python scripts/iterate_ghj.py robustness
uv tool run --from uv==0.12.23 uv run --locked --default-index https://mirrors.aliyun.com/pypi/simple/ python scripts/iterate_ghj.py freeze
# 提交configs/ghj_stability_selection.json后，才能执行测试阶段。
uv tool run --from uv==0.12.23 uv run --locked --default-index https://mirrors.aliyun.com/pypi/simple/ python scripts/iterate_ghj.py test
uv tool run --from uv==0.12.23 uv run --locked --default-index https://mirrors.aliyun.com/pypi/simple/ python scripts/iterate_ghj.py summarize
```

开发种子固定1/2，alpha=.1/.3/1.0；只依据主条件alpha=.1的开发均值选择方法。
测试阶段固定alpha=.1、种子101/102/103，比较FedAvg、原融合方案与已冻结候选，不按测试结果改参。
`results/ghj_iteration_tail/`保存逐运行结果、完整曲线、环境与源码哈希；已有记录不覆盖，源码不一致时拒绝复用。
第一轮动量/FP16消融保留于`results/ghj_iteration/`，其有用反例整理在evaluation.md。
绘图：使用相同uv命令前缀执行`python scripts/plot_ghj.py`，输出中文PNG/PDF。

## 6. ghj端边通信迭代

仍使用上述锁定环境；本轮批量执行直接调用checkout内`.venv/Scripts/python.exe`，与锁定依赖一致。
`iterate_ghj_lan.py`每进程4线程、最多并行2进程。它保存逐运行源码哈希，已有输出仅在哈希相同时复用，
因此重新探索须指定新结果目录，不应覆盖已经冻结的证据。`results/ghj_lan/`为本轮唯一输出目录。

```powershell
# 默认环境已按第1节锁定安装；以下所有阶段也可使用同一uv前缀。
uv tool run --from uv==0.12.23 uv run --locked --default-index https://mirrors.aliyun.com/pypi/simple/ python scripts/iterate_ghj_lan.py screen
uv tool run --from uv==0.12.23 uv run --locked --default-index https://mirrors.aliyun.com/pypi/simple/ python scripts/iterate_ghj_lan.py stress
uv tool run --from uv==0.12.23 uv run --locked --default-index https://mirrors.aliyun.com/pypi/simple/ python scripts/iterate_ghj_lan.py freeze
# configs/ghj_lan_selection.json和对应源码提交并推送后再运行：
uv tool run --from uv==0.12.23 uv run --locked --default-index https://mirrors.aliyun.com/pypi/simple/ python scripts/iterate_ghj_lan.py confirm
uv tool run --from uv==0.12.23 uv run --locked --default-index https://mirrors.aliyun.com/pypi/simple/ python scripts/iterate_ghj_lan.py summarize
uv tool run --from uv==0.12.23 uv run --locked --default-index https://mirrors.aliyun.com/pypi/simple/ python scripts/plot_ghj_lan.py
```

新增CLI方法：`combined_fp16_tailavg_k2`（只改同步间隔）、`combined_lan16_tailavg`（只加LAN FP16）、
`combined_lan16_tailavg_k2`（两者均启用）；均固定云下行FP16与B/2尾窗平均。
确认方法为原`combined`、上一轮`combined_fp16_tailavg`和开发选出的候选，种子201—205、alpha=.1。
训练和模型选择只用开发val；确认结果不用于重新调整候选。新种子不等于新测试图像，见design.md与evaluation.md。
历史测试计划`configs/ghj_stability_selection.json`绑定上一轮源码；复现上一轮完整冻结流程应checkout `080d39f`，
不要在本轮源码上重写其哈希。单独运行任一方法可用`scripts/run.py`，但不能代替已冻结的批量确认协议。
