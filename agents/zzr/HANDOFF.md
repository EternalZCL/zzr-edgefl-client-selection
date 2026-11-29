# 当前续研交接（2026-11-29）

用户追加要求持续自主研究直到Macro-F1稳定提高。目标仍active、未完成；不降低CONTINUATION.md预登记门槛，不因反复失败标记目标完成。仅本地提交，不push/merge/晋级Champion。

## 第13轮已实施、待执行的覆盖状态

- 当前分支codex/zzr-paid-update-strata，提出hapt-v5-zzr-paid-head-update；v4已完整保留于9c1b868。下方153条状态是此前完成的检查点。
- update_strata_policy.py与服务器390维输出头差值反馈已实现；真实选择/缓存/提取/两次状态复制及冷预热实测，统一109原Oort单位=4.2074ms/轮，含预热，不降低原成本。
- 3项新专项（含两种优化器实际训练/恢复/回滚/收费）和41项共享回归全部通过。正式矩阵configs/round13.json将先提交后运行18次full：先六canonical桥接，再两优化器×递归/随机×3。
- 命令：uv run --locked --exact python agents/zzr/run_study.py agents/zzr/configs/round13.json。清单最后一次git提交为本轮源版本。当前尚无第13轮正式结果。
- 完成后运行reporting/protocol_bridge.py r13-paid-update-v1 r6-class-gradient-v1 --output v5-protocol-bridge.json；再运行analyze.py与continuation_summary.py的r13-paid-update-v1汇总，audit_continuation.py和progress_report.py。

## 当前可恢复状态（第12轮结束快照）

- 前12轮153/153登记开发运行全部complete（147full、6partial），0确认、0测试、0终态失败；另有工程测试/离线诊断不冒充研究重复。ghj372条原始历史全部保留。
- 当前v4分支codex/zzr-paid-gradient-selection，最后研究源0d54921，最终文档/记录提交用git log查看。原v3分支codex/zzr-three-round-research保留至19c0194。
- 完整最新表：[CONTINUATION_RESULTS.md](CONTINUATION_RESULTS.md)；假设→实现→设置→结果→下一轮依据：[CONTINUATION.md](CONTINUATION.md)。RESULTS.md仍是最初三轮的历史交付，不覆盖。
- 最关键负结果：高RMS原3种子+.001498，扩展6种子−.002460、2/6正；全部9唯一种子−.001141。强高loss−.010611；低loss−.015551；递归等权分层−.001428。没有稳定提升，不使用尚未消费的211…226新开发种子作无依据大规模搜索。
- v4协议hash 88ce5ed8d0d096dbe61a1febe81fca4e0c385ee026b80ad224220677dc7ce4cd。数据/模型/训练/B/LR/成本文件数值未改。六组v3/v4基线模型/日志/指标/字节完全一致。
- 153条全部通过reporting/audit_continuation.py：代码先提交、哈希、预算、步数、工件、继承文件和用户文档核验；check_repo --require-ready及sync --check通过。19工作区回归全部通过；核心v4修改后的41共享回归通过。没有活动训练进程。
- 所有工件保留在本地artifacts/zzr-r*/artifacts.zip及runs记录的SHA，未上传。峰值内存未知为null。
- 复现须checkout对应清单源提交；uv run --locked --exact python agents/zzr/run_study.py agents/zzr/configs/roundN.json。已有终态不可覆盖；reporting/prepare_replay.py生成新ID后先提交。当前源码不能直接运行早期源码清单。
- 新增反馈类策略费用明确测量（完整提取/select/observe/两次状态复制）；类别梯度34单位，几何分层43单位，原Oort每单位38.6µs。Intel测量相对原AMD校准的局限及初次profile判据失败/修正都保留在CONTINUATION.md。
- 用户未提交docs/course-requirements.md必须原封保留；SHA256=3039a07b36cb122086b34390641649c4e5d5fa72f6b01387e314af367dad402c。备份artifacts/zzr-three-rounds/course-requirements.preserved.md。不得把用户改动纳入研究提交。

## 下一研究方向（尚未实施/验证）

在新分支codex/zzr-paid-update-strata登记v5，仅扩展服务器已收到模型更新的390维输出头差值反馈；仍只向策略提供本轮已完成参与者，不探测未选当前loss、不额外客户端训练或消息。固定模型/SGD/聚合/B/LR/原成本系数不变，完整新增服务器工作另测另收费、预热也计费。

依据：当前六维bias控制信息很有限，且SCAFFOLD校正与选择器有交互。普通FedAvg的已付费完整模型差值可作为更丰富的代表性信号。用等大递归分层（每人条件入选概率1/5）比较匹配随机控制，分别用FedAvg/SCAFFOLD；原canonical SCAFFOLD和Uniform必须在v5重跑并核验桥接。小矩阵预计18full：2优化器×2选择器×3种子，加2canonical×3。无参数网格，首次只11/22/33；有实际依据才扩大种子。

实现注意：策略用单个稠密CPU张量缓存，减少Python列表复制开销；初始state缓存None以兼容identity JSON，训练后checkpoint支持Tensor。分层使用30×30 Gram矩阵的主方向，避免390×390大特征协方差。提取/缓存/分层/两次deepcopy完整实测，候选和随机控制统一保守单位。此优化是减少真实附加工作，不能降低既有系数或免费搬运信息。政策修改前保留v4分支，代码/协议/配置/测量先提交再实验。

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
