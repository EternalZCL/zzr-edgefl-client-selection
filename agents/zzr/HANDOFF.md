# 当前续研交接（2026-11-29）

用户已追加授权持续自主研究，直到 Macro-F1 稳定提高。目标仍未达成，按 CONTINUATION.md 预登记的阈值判断，不降低门槛。

- 当前分支 codex/zzr-paid-gradient-selection；最新已提交研究源 a488490。仅本地提交，禁止 push/merge/Champion 晋级。
- 原三轮完整交付和 v3 续研保留在 codex/zzr-three-round-research（19c0194）；下方旧交接是历史快照。
- zzr 已完成前六轮 93 次正式开发运行：60+12+6+15；ghj 372 条历史记录原封保留。
- 第4轮历史RMS有限偏置相对 SCAFFOLD +.001498、3/3正，未达 .005；第5轮无偏RMS分层 −.003184，0/3正。
- 第6轮类别梯度 match −.003457、stratify −.000873，未保留；付费随机反馈 −.003991。六组基线 v3/v4 模型/日志/费用/指标逐项完全相同。全部负结果和原始计费数据已提交。
- 协议 hapt-v4-zzr-paid-class-gradient，hash 88ce5ed8d0d096dbe61a1febe81fca4e0c385ee026b80ad224220677dc7ce4cd。仅新增已付费六维SCAFFOLD控制反馈及明确额外成本单位；数据/模型/训练/LR/B/成本文件数值不变。
- 第7轮正在执行 configs/round7.json，12 次完整预算，源 a488490。命令：uv run --locked --exact python agents/zzr/run_study.py agents/zzr/configs/round7.json。重新执行会跳过完整记录并从未完成 checkpoint 恢复；不要修改研究源码后继续旧清单。
- 第7轮实现5快速轮/5全员刷新轮交替，比较同策略FedAvg及SCAFFOLD+FastRandom探索0/.5。完成后运行 analyze.py r7-refresh-v1 和 reporting/continuation_summary.py r7-refresh-v1，按证据选择下一轮。
- 全部候选仅访问训练及开放验证。尚未使用新开发种子211…226；只有冻结后才登记两批8种子稳定复验。旧确认/测试已消费，不再查看。
- 已通过第6轮4项专项+41共享回归，第7轮2项专项。每轮先提交源码/清单/费用证据，再正式训练。
- 本地未提交 docs/course-requirements.md 是用户文件，SHA256=3039a07b36cb122086b34390641649c4e5d5fa72f6b01387e314af367dad402c，必须保留，不纳入研究提交。

以下原交付记录仅描述前60次，不代表当前总数。

---

# zzr 工作交接（2026-11-29）

## 结论与状态

三轮全部完成：18+12+30=60条新增登记研究运行（54 full、6 partial），均complete。另有共享41项与工作区6项工程测试（含短程训练/恢复）、数据访问审计和开销测量，不冒充独立科研重复。没有活动训练进程。

**不保留速度组批为优于最强基线的性能候选**，保留代码、效率诊断和负结果。新增6开发种子候选 .9002087471 / 原SCAFFOLD .9004929747，差−.0002842276、2/6正；全9种子差+.0001579693、3/9正，远小于.005。等参与组批减少同步等待并增加完整轮数，但未稳定提高主指标。不晋级Champion、不根据旧确认/测试调参。

## 分支、版本与继承

- 本地分支：codex/zzr-three-round-research，没有远端upstream，未push。
- 起点：ghj d24760b4c7d34694e2832a3aa6ec366157c716b6。远端main仍fc61c15；草稿PR #1 open/draft，Windows/Ubuntu CI通过（本轮开始时API核实）。
- 继承全部372条历史终态及强基线/数据/计费/训练代码，保留175次先前正式矩阵；不计本轮新增。ghj文件、共享核心/协议/成本/训练配置/数据与Champion指针均未更改。
- 协议hapt-v3-ghj-costs，hash aa3551b6b85b6074adcac1786f587a728a0d62fc3e041c4c4e6625b2d3be2fc0；B=9.836224400345905，LR=.1。
- 数据hash f3382a029de9e2179f545bc5e8d2f1b87a2ea798dd06e2b473cf6bcc7f6d9702；本轮只打开2748训练/799开放验证窗口，30/20人，确认/测试运行0。
- uv0.12.23、CPython3.11.17、checkout .venv及锁定CPU依赖不变。首次托管解释器目标缺失，uv恢复同版本；未重新校准或预处理。

## 精确源码、配置与结果

| 轮次 | 源码commit | manifest | 终态ID |
| --- | --- | --- | --- |
| 1 | f1733bc9add29c610c7d1436459dad142457726f | configs/round1.json | zzr-r1-diagnosis-v1-001…018 |
| 2 | acfeaa980d2c02ebeb76fd23dcefde5c703584e0 | configs/round2.json | zzr-r2-batching-v1-001…012 |
| 3 | 222c5b488ba54251754560f8255747b690b48cf0 | configs/round3.json | zzr-r3-replication-v1-001…030 |

路径相对agents/zzr。源码与精确配置先提交，后运行；最终文档/记录提交在源码提交之后，交付commit用git log -1查看。

policy.py：每30个参与位置全部用户各一次，随机化身份/速度档顺序后组批；group_by_speed=False是同代码消融。FedAvg/SCAFFOLD×组批/不组批4组全部保留，无参数搜索。
新策略/消融统一以现有oort成本档38.6µs作为明确的保守计费上界，不是Oort算法。实测select+observe中位8.35–8.50µs、p99≤34µs；原始测量在evidence/selector-cost-envelope.json；换策略/成本导致证据哈希失配则拒绝执行。

## 交付与复现

- [RESULTS.md](RESULTS.md)：三轮研究与逐种子配对结论。
- [RESEARCH.md](RESEARCH.md)：时间顺序及预注册规则。
- [REPRODUCE.md](REPRODUCE.md)：原命令、新ID重训与证据核验。
- [MIDTERM_OUTLINE.md](MIDTERM_OUTLINE.md)：8页提纲，HAPT整理、48维公式、数据/训练流程、进展和计划。
- runs/*.json为不可变终态；evidence/combined.json及三轮CSV/JSON含完整正负结果。
- artifacts/zzr-r*/artifacts.zip含真实日志/配置/成本/模型/摘要；全部60个SHA已核验，URI/SHA见每条run及combined.json。工件仅本地，未上传。
- evidence/mechanism-checks.json：100轮每人20次与client RNG一致；同构3对轨迹/模型/预算/分数完全一致。
- evidence/delivery-audit.json：60个提交先于运行、预算/步数/哈希与历史源码保留核验。

## 验收与用户文件

41项共享回归（改动前后各一次）、6项专项、check_repo --require-ready、sync_leaderboard --check通过。运行中check_repo曾因派生索引尚未同步而报告stale，活动完成自动同步后已通过，不是训练失败。Git身份原未配置，使用main作者身份作为单次commit选项，未改全局设置。

用户未提交docs/course-requirements.md完整保留且未加入研究提交；SHA256=3039a07b36cb122086b34390641649c4e5d5fa72f6b01387e314af367dad402c。备份artifacts/zzr-three-rounds/course-requirements.preserved.md。最终工作区仅此文件保持dirty。

## 下一步与恢复边界

没有未完成活动。原活动遇complete跳过；失败不得覆盖；同种子重跑不增加独立n。第1轮需原源码checkout或REPRODUCE中的新ID流程，不能混用改后源码冒称原commit。
不建议继续微调速度组批追逐旧开放分数。尚未验证的下一假设是已付费历史反馈能否预测训练收益；先小型诊断，再预注册单一策略/匹配控制。新正式评估必须另登记新数据/新受试者、协议及矩阵；旧确认/测试不可再次当独立验证。本轮不push、合并或晋级。
