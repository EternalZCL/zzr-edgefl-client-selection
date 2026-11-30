# EdgeFL Client Selection

面向异构云边感知的联邦学习客户端选择课程研究项目。成员为 `zzr / zzw / ghj / xyk`，各自独立工作区；本次整合 ghj 与 zzr 已发布成果，完整保留各自的提交、实验记录和负结果。

共享实现已包含真实 HAPT 数据审计、完整基线、实测成本校准、全预算开发/确认/正式矩阵、等更新数诊断、不可变记录和检查点恢复。实际完成数量与结论分别见 [zzr 成果入口](agents/zzr/README.md)、[ghj 交接](agents/ghj/HANDOFF.md) 和生成的共享状态。

本次核心正式矩阵已完成175/175次；[中文报告与六类图表](docs/ghj-study/研究报告.md)、[机器完成摘要](agents/ghj/COMPLETION.json)、[完整交付与恢复说明](docs/ghj-delivery.md)可直接审阅。主条件候选相对预选SCAFFOLD的配对差为-.006987，未证实优势；完整负结果保留。远端上传及团队审阅状态单独记录，不等同本地完成。

2026-11-30继续完成了[60次稳健性补充实验](agents/ghj/sensitivity/README.md)，含双向速度映射、Dirichlet标签偏斜和另一组设备倍率。
[全部结果与逐种子配对比较](agents/ghj/sensitivity/报告.md)、[图表](agents/ghj/sensitivity/sensitivity-overview.png)与[CSV](agents/ghj/sensitivity/results.csv)已保存。
补充分析沿用冻结候选及原测试窗口，属于核心测试完成后的探索性验证，不能称为235次均在首次测试前预注册；原175次核心结果、原协议与开发排行榜保留。

## 团队成果与协议边界

| 工作区 | 已保存的工作 | 入口 |
| --- | --- | --- |
| zzr | 31轮、390条终态（384完整预算+6等轮数诊断），含基线重放；另有机制诊断，尚无稳定提升 | [结果总表](agents/zzr/CONTINUATION_RESULTS.md)、[最新交接](agents/zzr/HANDOFF.md)、[中期提纲](agents/zzr/MIDTERM_OUTLINE.md) |
| ghj | 372条历史终态（含175次核心正式矩阵），另有60次探索性稳健性补充；尚无稳定优势 | [核心报告](docs/ghj-study/研究报告.md)、[补充报告](agents/ghj/sensitivity/报告.md) |
| zzw / xyk | 当前合入内容仍为个人工作区模板，无已发布个人实验记录 | 各自agents目录 |

当前共享执行协议为 `hapt-v10-zzr-control-residual`；ghj历史研究冻结于v3，zzr各轮也有对应的协议版本。**代码合并不会把历史记录升级到当前协议，也不会将不同划分或协议的成绩混榜。** 重跑旧活动应使用记录中的冻结提交，详见[整合与复现说明](docs/research-integration.md)。

两位成员的源码与摘要已整合；模型检查点等大工件仍按各自交付说明取得。共享主榜汇总762条普通终态；ghj补充60条在独立目录保存，不纳入开发主榜。合并不代表Champion晋级，科研运行状态以个人HANDOFF为准。

最新补充包含zzr截至`0dae1c0`的下一批类别分层、分类边界诊断和独立核验：前者的更新误差×时间仅改善1.3%–2.7%，未达预设10%门槛；后者确认降噪确实改善训练分类边界，但不能据此宣称完整预算下Macro-F1提高。正式记录数量不变，研究保持暂停。代码、失败记录和紧凑证据一同发布，见[整合补充说明](docs/research-integration.md)。

## 开始与复现

全员使用 uv **0.12.23**、CPython **3.11.17**、checkout 独立 `.venv`，不改变已提交依赖锁。首次 clone：

本机全局uv版本不同时，可将命令开头的`uv`替换成`uv tool run --from uv==0.12.23 uv`，使用隔离工具缓存中的正确版本，无需修改全局uv或实验依赖。本会话使用的就是此方式。

```powershell
uv sync --locked
uv run --locked --exact python scripts/check_environment.py
uv run --locked --exact python scripts/smoke_train.py
uv run --locked --exact python scripts/validate_pipeline.py --prepare
uv run --locked --exact python scripts/check_repo.py --require-ready
uv run --locked --exact python -m unittest discover -s tests -v
uv run --locked --exact python scripts/sync_leaderboard.py --check
```

ghj历史正式矩阵须在独立、干净checkout检出 `80810c2`（v3及完整交付）后执行；不能直接用当前main的v10重跑旧清单。该历史版本中的命令为：

```powershell
uv run --locked --exact python scripts/research.py campaign configs/final/core-final-v2.json
```

已发布终态不覆盖；重复执行会跳过现有终态，未完成运行从原子检查点恢复。新机器使用冻结配置与原参考成本；重新实测成本意味着新协议。详细阶段顺序、单次运行与恢复见 [执行说明](docs/ghj-execution.md)。

要实际重训全部175行而保留原摘要，使用新的复现活动ID：

```powershell
uv run --locked --exact python scripts/replay_campaign.py --replicate-id core-final-replay-v1
```

它只复制原冻结矩阵并更换记录ID，不能改变方法或种子，复现结果不能冒充更多独立重复。

## 科学协议

- 真实 UCI HAPT，30 位用户、6 类，训练/验证/测试原始采样区间零重叠；48维特征、48→64→6 MLP。
- 每轮6人，每人4步SGD，等客户端聚合；固定模拟预算下最后一个完整轮次的客户端平均 Macro-F1。
- 开发仅20人开放验证，确认另10人；算法冻结后才在30人独立测试片段上执行175行矩阵。
- Uniform、FedProx、SCAFFOLD option II、随机轮转、Fast/Random、Oort有限适配，以及ghj等待覆盖候选。Local-only、Centralized为曝光匹配参考。
- 预注册开发种子11/22/33，正式种子101..105；全部基线调参、候选、消融、负结果、修订与中断记录保留。
- 研究代码 commit、配置/成本/数据/协议哈希、逐轮日志与模型检查点可审计。smoke和partial不混入完整B主榜；确认/测试的j_dev永远为空。

完整固定条件、成本修订、Oort适配局限和统计边界见 [PROTOCOL](PROTOCOL.md)。工程通过不等于团队人工评审；Champion不会自动晋级。

## 导出报告

全部矩阵完成后，生成已核验工件的中文报告、原始CSV和JSON：

```powershell
uv run --locked --exact python scripts/report_research.py --output artifacts/report
```

绘图使用独立工具环境，避免修改实验依赖：

```powershell
uv tool run --from matplotlib==3.10.7 python scripts/plot_research.py artifacts/report
```

PDF导出脚本 `scripts/export_report_pdf.py` 使用独立的 reportlab 环境及中文 TrueType 字体；图表同时输出PNG/SVG/PDF。生成后的PDF需渲染检查，不能只以成功写文件作为排版验收。

## 协作与目录

个人策略/配置在各自 `agents/<name>/` 维护；共享核心修改需协议审计和配对验证，通过PR整合。共享派生文件由 `scripts/sync_leaderboard.py` 生成，不手工拼接不同版本成绩。

- [共同目标](shared/OBJECTIVE.md)、[全局状态](shared/GLOBAL_STATUS.md)、[开发榜](shared/LEADERBOARD.md)
- [贡献规范](CONTRIBUTING.md)、[协作](docs/collaboration.md)、[环境](docs/environment.md)、[记录](docs/experiments.md)
- [任务验收](docs/roadmap.md)、[原始规划](docs/project-plan.md)、[课程要求](docs/course-requirements.md)

原始规划保留为历史依据；本README与当前CLI说明可执行能力。仓库邀请、分支保护、外部上传及人工审阅需实际GitHub账号和权限，不把本地完成冒称远端已集成。
