# 第22轮准备状态（2026-11-29）

第21轮12/12完成（源63bca9c），累计264条。SCAFFOLD纯速度组−.000360，166.333轮对随机组141.333，吞吐有效但F1无稳定提高；FedAvg对canonical仍−.003908。完整结果见CONTINUATION.md。

第22轮tier_balance_policy.py固定SCAFFOLD做组间轮转×组内低参与优先2×2，共12full，主候选双开。两条独立RNG确保组内开关不会改变档位序列；联合每15个预热后轮次每人恰好3次，不声称每轮条件iid。四臂完整收费62单位=2.3932ms/轮，预热也付费。v1测量的预热注释有遗漏，已保留审查记录和v2实测，不曾用v1训练正式实验。

configs/round22.json须先提交后run_study.py。当前整套个人测试正在执行，R22尚无正式结果。专项已验证完整周期、同档位序列、恢复和非空状态预算回滚。按固定门槛决定后续；绝不把扩展设置、更改原数据/模型/成本系数/B或使用旧确认/测试作为获得正结果手段。

---

# 第21轮准备状态（2026-11-29）

第20轮15/15完成，累计252条开发终态；源3d6ec4e，高梯度一致性−.009010、低−.034334，拒绝该性能方向。六个v6/v7 canonical完整模型/日志/费用桥接一致。v7协议hash e7880564d35f448398d28d02042a73b8dca89fe73abb09291fcd13ef1f9ba388，原成本/数据/模型/B保持。当前仍codex/zzr-paid-gradient-moments，本轮不改共享核心。

第21轮pure_tier_policy.py：每轮按组大小选一个速度组、组内均匀抽6，条件入选概率每人1/5；匹配固定随机组同大小、同随机调用。同构模型/日志完全相同及真实恢复测试通过。与原5轮覆盖循环不同，不强制短周期覆盖，消除所有异构组内等待但可能增加组成相关性。

configs/round21.json固定SCAFFOLD/FedAvg×速度/随机组×3种子=12full。39单位=1.5054ms/实际选择轮，同费，包括完整状态复制和首次建组；无额外梯度/loss反馈费用。源码/配置/计费先提交后run_study.py；当前尚未正式训练R21。主对照始终v7canonical SCAFFOLD，达到CONTINUATION.md门槛才扩种子；无成功结论。

---

# 第20轮实施覆盖状态（2026-11-29）

当前本地分支codex/zzr-paid-gradient-moments，v7。下方237条是已完成v6检查点，完整保留于ab4cf5a。

已实现只读既有4步梯度Welford统计、两个标量的真实上传与selected-only反馈、客户端新增单步计算按速度倍率收费及服务器费用。模型/SGD/数据/B/原成本不变。gradient_moments_policy.py在均匀12人池选6个历史校正梯度平均模方/离散度最高者；low/random对照同费，零分母规则及完整假设见CONTINUATION.md。

完整实测附加收费：服务器50原Oort单位=1.9300ms/轮；每个本地step增加4单位=.1544ms并乘设备倍率。预热也收费，真实新增上行字节另计。原始profile与完整SHA在evidence/gradient-moments-cost-v1.json。四项真实训练/计费/恢复专项通过；共享/个人整套测试正在运行，正式矩阵须先提交后启动。

configs/round20.json共15full：6个SCAFFOLD/Uniform基线桥接，再high/low/random×3开发种子。命令uv run --locked --exact python agents/zzr/run_study.py agents/zzr/configs/round20.json。当前尚无R20正式结果；完成后用reporting/protocol_bridge.py r20-gradient-moments-v1 r19-memory-v1 --output v7-protocol-bridge.json验证6组精确桥接，并汇总/审计。保持原筛选与两批8新种子稳定门槛；禁止旧保留集访问和远端写入。

---

# 最新自主研究交接（2026-11-29，第19轮结束）

目标active，**尚无Macro-F1稳定提高**，继续研究而非宣称完成。用户授权自主决定方向/迭代；全部原实验边界有效，不push、不合并、不晋级Champion，不打开旧确认/测试。稳定判定固定在CONTINUATION.md：候选冻结后两批8个新开发种子，两批均正、总均值≥.005、至少12/16正且配对95%区间下界>0。211…226尚未消费；旧11…99都是开发资料。

## 可恢复状态

- 当前分支codex/zzr-paid-loss-memory。前19轮237/237正式开发终态complete（231full、6partial）；包括重复桥接/原种子复跑，不能称237个独立试验。ghj372条继承成果全部保留；新增确认/测试0次。
- v6协议hapt-v6-zzr-paid-warmup-memory，hash 907317a0a7382ea8e40f88b8dd3371e88ac592fd65be9ae6efe95da0312d4f72。只为标量缓存策略增加selector_cost_during_warmup计费选择，基线默认False；原数据/模型/SGD/聚合/LR/B/成本系数未改。
- v5完整222条保留于codex/zzr-paid-update-strata的ee21f73；v4完整153条保留于codex/zzr-paid-gradient-selection的9c1b868；v3原分支codex/zzr-three-round-research至19c0194。不要重置其他分支。
- 最新性能源4eb2956，对应configs/round19.json、r19-memory-v1，共15full。先6个canonical v5/v6桥接，后two/last/random×11/22/33。全部桥接模型/日志/字节/预算/指标严格相同；前v3/v4/v5桥接也保留。
- 新策略memory_policy.py：原均匀12人候选池选高RMS的6人，仅把last改为最近两次均值；匹配last/random同源码同费11原Oort单位=.4246ms/轮，预热也收费。two=.899076，对canonical−.002527、1/3正；last=.891922，random=.900875。不扩种子，不扫描记忆窗口长度。
- R17组批复选−.005785，R18方向共识−.002849；R4/9高RMS9唯一种子−.001141。全部负结果保留，不能从弱匹配控制的低分宣称成功。

## 机制诊断与下一步

两次反馈均值对下一次RMS预测误差在3种子都下降约8%–12%，但未转化为主指标收益。last收费增加使各种子少1轮，训练前缀严格相同；seed33末轮由147轮.901461变146轮.871427。是末轮敏感性证据，不能降低费用、改用最好checkpoint或更改末轮指标。

最新离线梯度诊断源93703ba，只读hook收集既有SGD梯度，3个canonical完整模型/日志精确桥接；新增独立种子0。历史→下次梯度离散度秩相关.670/.612/.642；loss一致性mean/RMS与之仅−.183/−.229/−.188；RMS相关约.735–.762。四步对应不同局部参数，离散度包含模型漂移，不是固定模型的纯噪声。原始观测artifacts/zzr-diagnostics/gradient-noise-v1.json及SHA在evidence/gradient-noise-diagnosis.json，全部保留；reporting/gradient_noise_diagnosis.py复跑改用新replay输出，不覆盖原数据。

下一方向尚未实现/登记正式矩阵：检验真实局部梯度离散度/校正更新信号与loss代理差异。若实施，先单独协议版本化，保持参数更新完全相同；新增只读梯度统计本地费用须按设备倍率计、真实标量上行字节和服务器处理全部计费，预热也付费；canonical重跑与精确桥接。RMS相关高且低loss已失败，因此不能把低噪声必有效当作已知结论；仅小规模对称控制有依据才扩种子。请先读CONTINUATION.md的所有停止规则，避免重开已否证网格。

## 复现、检查与文件保护

- 全部237条通过reporting/audit_continuation.py，check_repo --require-ready、sync_leaderboard --check通过；v6后共享41项、个人33项测试通过。日志artifacts/zzr-three-rounds/v6-shared-regression.txt与continuation-workspace-tests-v6.txt。无活动训练进程。
- uv0.12.23、CPython3.11.17、既有.venv/锁文件不变。源提交checkout后：uv run --locked --exact python agents/zzr/run_study.py agents/zzr/configs/round19.json。已有终态跳过；新重训用reporting/prepare_replay.py生成新ID、先提交。当前源码不能直接运行旧源码清单。
- 汇总：analyze.py r19-memory-v1、reporting/continuation_summary.py r19-memory-v1、reporting/progress_report.py。详细轨迹/权重/config/成本在各run的本地artifact_uri，ZIP SHA均审计；峰值内存未知为null。未上传工件。
- 用户docs/course-requirements.md必须保持未提交，SHA256=3039a07b36cb122086b34390641649c4e5d5fa72f6b01387e314af367dad402c，备份artifacts/zzr-three-rounds/course-requirements.preserved.md；不得顺手stage。只提交个人工作与明确版本化核心/脚本生成派生视图。
- 最初三轮报告RESULTS.md保持历史不重写；完整续研假设/实现/设置/结果/结论/下轮依据CONTINUATION.md；表CONTINUATION_RESULTS.md；个人日志RESEARCH.md；HAPT/48维公式/训练与研究进展MIDTERM_OUTLINE.md。
- 最初远端main/PR1/Windows与Ubuntu CI核验是开工时快照；本轮没有远端写入。研发源提交和实际结果不应当作远端已合并。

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
