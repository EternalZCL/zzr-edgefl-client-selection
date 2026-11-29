# 第19轮实施覆盖状态（2026-11-29）

最新已完成是R18，总222条开发终态（216full、6partial），全部审计通过，R18源dc7722b；high方向一致性对canonical−.002849，不扩种子。下方213条是R17历史检查点。

当前本地分支codex/zzr-paid-loss-memory，v5完整检查点ee21f73保留在codex/zzr-paid-update-strata。v6仅补充标量缓存选择器的显式预热付费，默认基线路径不变；原训练/数据/预算/系数不动。新策略memory_policy.py在原均匀12人池上改用最近两次RMS均值；last/random同源码同费对照，不能以弱对照宣布成功。

离线诊断对3个canonical模型与日志精确复现，两次平均的下一次RMS误差下降约8%–12%，尚不能推断F1提高；失败的初次8轮诊断与工程断言均如实保留。完整附加工作实测，固定11原Oort单位=.4246ms/轮，包括5轮预热；没有免费缓存。

第19轮清单configs/round19.json共15full，先六个canonical v5/v6桥接，再two/last/random×三种子。必须提交源码/配置/计费证据后运行。命令：uv run --locked --exact python agents/zzr/run_study.py agents/zzr/configs/round19.json。当前正式结果尚未产生；执行后用reporting/protocol_bridge.py r19-memory-v1 r13-paid-update-v1 --output v6-protocol-bridge.json核验六组，并用analyze.py/continuation_summary.py汇总。稳定目标未达成、211…226尚未消费、不push/merge/Champion；用户课程要求文件完整保留。

---

# 当前续研交接（2026-11-29）

用户要求自主迭代直到Macro-F1稳定提高。目标尚未达成；不降低CONTINUATION.md预登记门槛，不push、不合并、不晋级Champion。

## 当前已完成证据与恢复

- 前17轮213/213登记终态complete（207full、6partial），新增确认/测试0次。ghj的372条全部保留，不能计为zzr贡献。代码、精确配置、提交与工件SHA见runs/；完整逐轮表见CONTINUATION_RESULTS.md，逻辑链见CONTINUATION.md。
- 当前独立本地分支codex/zzr-paid-update-strata，协议hapt-v5-zzr-paid-head-update，hash dd9be9568985b828bbac358e80ec6c6c1755d9f18eeedc879e9ad07504dcb4cf。v4全部153条保留于codex/zzr-paid-gradient-selection的9c1b868，原v3至19c0194。
- v4/v5只扩展已付费服务器反馈并加收实测附加工作；原数据/模型/SGD/聚合/LR/B/成本文件数值没变。六组canonical SCAFFOLD/Uniform在两个版本桥接中均为模型/日志/指标/字节完全相同，不是新增独立种子。
- 最后已完成研究源e927cf0（R17）。R13原始头更新和R14方向分层均未赢主对照；R15相对loss离散度−.001334；R16连续复选对匹配控制+.004027，但对canonical−.001093；R17与速度组批结合退化至−.005785。停止复选长度与绝对loss强度搜索。
- 旧RMS三种子+.001498在六开发种子反转至−.002460，全九唯一种子−.001141。尚未消费211…226；不得将同一开放数据的种子复验称为新数据验证。
- 新头更新策略原收费109原Oort单位=4.2074ms/轮，预热也扣费。真实缓存工作审计全部均值在原收费内；保留首个候选wall130s/CPU11.39s异常，原因未知，不篡改/删除数据。跨原AMD与本Intel计费的限制见PROTOCOL及CONTINUATION。
- 共享41项回归已在v5修改后通过；截至R16工作区27项通过，R17另2项通过。全部207条R1–16审计通过；213条的最终审计将在本轮保存时更新。不把正在做的检查提前写成通过。
- 工件在artifacts/zzr-r*/artifacts.zip，实际模型/日志/配置仅本地，峰值内存未知为null。既有终态不能覆盖。

## 正在准备第18轮

alignment_policy.py用已付费单位头更新与全员平均方向的点积，在均匀12人池中选6人；high/low/random×3种子共9full。新方向有参与偏差且缓存陈旧，须报告CV/覆盖并与canonical比较。不得把降低代理误差当成主目标改善。先完成源码/配置/完整附加工作计费测量及提交，后运行。确切进度以configs/round18.json是否存在、git log及runs/为准。

运行：uv run --locked --exact python agents/zzr/run_study.py agents/zzr/configs/round18.json。
汇总：analyze.py r18-alignment-v1；reporting/continuation_summary.py r18-alignment-v1；reporting/audit_continuation.py；reporting/progress_report.py（均uv run --locked --exact python前缀）。
旧轮复现须checkout其清单最后修改的源码提交；当前tree不能直接重跑旧清单。已有记录跳过；新重训用reporting/prepare_replay.py创建新ID，先提交，不能冒称新增种子。

## 用户文件与交付

保持docs/course-requirements.md未提交，SHA256=3039a07b36cb122086b34390641649c4e5d5fa72f6b01387e314af367dad402c；备份artifacts/zzr-three-rounds/course-requirements.preserved.md。只stage个人文件和同步脚本产生的三个派生视图。不要覆盖ghj或Champion。

MIDTERM_OUTLINE.md保留HAPT筛选/数据整理、48维公式、训练和实际进展；RESULTS.md是原三轮历史报告，保持不重写。RESEARCH.md是个人日志入口；更完整的新轮次见CONTINUATION.md。远端main/草稿PR1/CI状态只是开工时核验快照，没有上传本轮本地分支。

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
