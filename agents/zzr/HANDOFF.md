# 最新自主研究交接（2026-11-29，第22轮结束）

目标仍active、尚未稳定提高；继续研究，不降门槛、不把小样本正差称成功。只本地提交，不push/merge/Champion，不读取旧确认/测试。CONTINUATION.md固定稳定规则：冻结候选后两批8新开发种子，两批均正、总均值≥.005、至少12/16正且配对95%区间下界>0。211…226仍未使用，11…99都是旧开发种子。

## 当前可恢复状态

- 当前分支codex/zzr-paid-gradient-moments，276/276开发终态complete（270full、6partial），正式失败0，新增确认/测试0。包含重复桥接与同种子配置，不能称276个独立重复。ghj原372条及175正式矩阵完整保留。
- v7 hapt-v7-zzr-paid-gradient-moments，hash e7880564d35f448398d28d02042a73b8dca89fe73abb09291fcd13ef1f9ba388。新增只读既有4步校正梯度的两标量统计，真实上行字节和新增本地/服务器工作计费；数据/模型/SGD/聚合/LR/B/原成本系数不变。
- v6完整237条保留于codex/zzr-paid-loss-memory的ab4cf5a；v5完整222条于codex/zzr-paid-update-strata的ee21f73；v4完整153条于codex/zzr-paid-gradient-selection的9c1b868；v3原分支至19c0194。
- R20源3d6ec4e，15full：高梯度一致性−.009010，低−.034334，同费随机+.001368（不支持主候选）。6个canonical与v6模型/日志/指标/字节/预算严格相同。完整额外收费服务器50单位=1.93ms/轮；本地每步4单位=.1544ms再乘设备倍率，预热同费。
- R21源63bca9c，12full：纯速度组按组大小抽档、档内均匀6人，每人条件概率1/5；SCAFFOLD−.000360，166.333轮对同费随机组141.333，FedAvg−.003908对主SCAFFOLD。收费39单位=1.5054ms/选择轮，预热为原uniform路径。停止直接扩种子。
- R22最新性能源723c777，12full：组间轮转×组内低参与优先四臂；独立组/组内RNG确保组内开关档位序列一致。g1c1−.003096，g1c0−.001713，g0c1−.001395，g0c0−.001180，均未达门槛。联合CV .0150对照.1925；公平曝光机制成立但准确率没有提高，不再扫大小/周期/开关。
- R22所有臂62单位=2.3932ms/轮，预热也收费。初版profile注释漏掉第二RNG的预热复制工作，正式训练前修正/重测v2，v1原始数据与review保留，v1正式运行0；v2保持v1费下限，无事后降费。

## 最新机制证据

reporting/tier_balance_mechanism.py对全部12真实运行验证：预热后纯速度档、checkpoint计数与日志一致、联合所有完整15轮每人3次；6对组内开关的档位/模拟时间/字节/费用轨迹完全相同。evidence/tier-balance-mechanism.json。

既有loss-memory诊断虽使下一次RMS预测误差下降8%–12%，实际F1仍负。R19收费导致相同训练前缀少一轮，seed33从147轮.901461变146轮.871427：末轮敏感性，不能据此降费或改用最好checkpoint。梯度离散度诊断历史→下次秩相关约.61–.67，但R20一致性偏置没有获益；离散度含局部漂移，不能称纯噪声。

## 下一方向：仅待诊断，尚未实现

先检验SCAFFOLD历史控制更新的可预测性，再决定选择器。只读重放11/22/33 canonical，记录服务器已计算的6维bias旧/新控制与访问间隔；严格核验全模型与日志。可用process-local wrapper将train_local的数据tensor指针映射到client ID，随后在scaffold_controls返回时记录只读clone，禁止修改共享源代码/数值。额外日志是离线诊断，不算新独立种子或免费策略信息。

比较历史控制变化量及间隔对下次控制变化的预测性，和简单age、随机代理比较；可检验old_change_squared / old_gap_squared * current_age_squared，但不能预设线性漂移或无噪声。若无一致信号不实施；若有，使用已有v4 paid selected-only六维控制反馈，完整测量缓存/选择/复制成本，先登记小矩阵，不增加当前未选用户探测。该方向尚未登记正式矩阵，也无效果结论。不要重开已停止的loss强度、复选长度、组批周期网格。

## 检查、复现和保护

- v7共享41项回归通过；R22最新个人41项通过，包括非空状态预算边界回滚，日志artifacts/zzr-three-rounds/v7-shared-regression.txt与continuation-workspace-tests-r22.txt。check_repo --require-ready和sync --check已通过；276条全量audit已通过，代码先提交、配置/协议/数据/成本/工件哈希、完整预算和步数全部有效，证据evidence/continuation-audit.json。无活动训练进程。
- uv0.12.23/CPython3.11.17/既有.venv与锁不变。完整源提交checkout后：uv run --locked --exact python agents/zzr/run_study.py agents/zzr/configs/round22.json；原ID跳过，新重训用reporting/prepare_replay.py新ID并先提交。当前源码不能直接运行旧源码清单。
- artifacts/zzr-r*/artifacts.zip保存配置/成本/模型/完整日志，runs/含源提交、种子、协议/配置/数据/成本/ZIP SHA，未上传；峰值内存未知null。CONTINUATION_RESULTS.md最新全表，CONTINUATION.md全部推理链与负结果；MIDTERM_OUTLINE.md重新收敛为8页提纲，RESULTS.md保留原三轮历史。
- 用户docs/course-requirements.md保持未提交，SHA256=3039a07b36cb122086b34390641649c4e5d5fa72f6b01387e314af367dad402c；备份artifacts/zzr-three-rounds/course-requirements.preserved.md。不stage用户改动，不覆盖ghj/Champion。只有明确版本化共享源与脚本生成派生视图可提交。
- 远端main/草稿PR1/Windows与Ubuntu CI仅有开工时核验快照；本轮未向远端写入；新增v7代码只完成本地Windows验证，未运行新的Ubuntu CI。目标未达成，不能标complete或因负结果标blocked。

下面原交接仅描述最初60次。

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
