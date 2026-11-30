# 当前研究：原R26分类边界诊断已登记，尚未运行（2026-11-30）

目标active；上一e50ee92下一批类别分层失败结论保留。当前在同一本地分支检查原R26固定分组的参数方差改善是否消失于训练分类margin；不新建候选，不改变原head曲率或soft-F1失败gate。完整定义、复现和支持规则见CONTINUATION末节及configs/decision-margin-diagnosis.json。代码先提交后运行；合成JVP/有限差分/设计矩验证通过，尚无真实结果。main4452617、390正式记录和全部团队历史不变。

---

# 最新检查点：下一批类别信息准确，固定分层gate失败（2026-11-30）

目标active，尚无稳定Macro-F1提升。当前本地分支codex/zzr-next-batch-labels，基于已发布main4452617；本轮研究源码e94c21c、独立审计19d5863均已提交并实际完成exit0。没有正在运行的研究进程；正式仍390条，211…226未用。以下最新结果优先于“尚未运行”等历史登记。


## 下一批标签计数诊断完成：缓存准确，但机制改善不足（2026-11-30）

假设→已选客户端参与结束后克隆私有RNG，缓存下一次4×16训练类别计数；该信息不会因模型漂移失效，等边际分层可能减少实际更新噪声。实现→固定最大坐标方差递归分组、6组各5人均匀抽1；对照静态训练类别比例分组、随机分组和canonical均匀6/30。配置与代码e94c21c先提交后运行；这属于main4452617合并后的新增本地研究，共享生产接口未改。

设置→仅训练数据，原12冻结状态、每用户原8局部流。先核对原oob实际batch日志，再真实重放2880次局部调用/11520步SGD，所有3526维更新与旧探针逐值一致。旧样本重放不能算新增独立重复；本轮0新开放/确认/测试评价，0新完整B结果。

| seed | 主MSE×时间 / uniform | 相对uniform下降 | 主 / 静态类别分组 | 主 / 随机分组 |
| --- | ---: | ---: | ---: | ---: |
| 11 | 0.987017543 | 1.298% | 0.984095986 | 0.982063919 |
| 22 | 0.979739581 | 2.026% | 0.970723513 | 0.969479689 |
| 33 | 0.973254944 | 2.675% | 0.980882018 | 0.978021447 |

结果→11/12状态优于uniform；三个seed均优于静态/随机分组；合计差的jackknife MC近似95%下界为uniform 3.650185736e-5、static 3.405097319e-5，均正。但所有seed均未达到预登记的至少10%下降，因此完整机制gate失败。MC界是同一12状态探针的数值不确定性，不能当独立FL种子的统计结论。额外信息计算、真实metadata与服务器成本仍未知null，省略这些费用只是乐观诊断。

机制解释→缓存本身不是本轮限制：2598条原调用/10392批抽样精确重建，2508次后续真实调用与此前预测一致，最大间隔32/34/30轮，五轮预热后全体缓存齐全，90个末私有RNG与旧检查点一致。每个用户最后一个预测没有下一次实际调用，共90个，明确不计入已验证预测。5478次lookahead检查不推进原RNG；新2880探针的11520实际批次也逐一核验。

只看总更新MSE、不乘时间的比例为0.987193/0.979870/0.973971；平均时间比例0.999865/0.999767/0.999358，说明弱改善主要来自条件更新方差，几乎没有吞吐改变。均匀基线的共同全体用户小批量均值方差占总MSE约14.51%/12.17%/12.97%，已按8流ddof=1完整计入，未通过漏掉该项放大收益。所见证据只能说明固定六维计数规则减少了很小一部分更新差异；尚不能认定具体剩余误差由哪个特征或用户机制主导。

工作量→训练侧24.108737秒；2880重放局部调用、11520 SGD步、184320样本训练；没有新全预算训练。源e94c21c进程正常exit0。审计源19d5863也正常exit0：独立重数5478个类别向量、2508条缓存对应、重建11520个探针batch；384个选择/时间格用Gram联合包含概率与独立两两总体方差公式重算，每个分层格穷举15625个组合、每状态均匀穷举593775个组合。最大条件方差差1.735e-18、期望时长差4.164e-17；分组标量参考及jackknife/gate一致。审计0新SGD/神经前向/开放评价；没有把原探针更新核对虚报成审计中再次执行。

结论→停止该固定六维原始下一批计数/坐标分层规则，不改轴/表示/流数/阈值补救，也不扩种子或进入正式策略。保留真实的小幅机制信号与失败判定；不能说Macro-F1提高。正式仍390=384full+6partial，新的211…226仍未使用，主最强对照仍canonical SCAFFOLD。

下一步依据→R26/R31以及本轮再次提示，参数更新方差属于代理，不能直接推断F1收益。下一研究应先检查已有诊断是否已覆盖“更新对分类决策边界的扰动”，再登记只用训练样本的功能变化诊断（例如固定正确类与当前最强错误类的margin变化），判断过去方差下降是否落在对分类无关紧要的方向。这是尚未实现、未登记gate的研究问题，不是已有新方法或效果，不重开本轮失败规则；不据旧确认/测试选择方向。

复现入口：对应源码运行`uv run --locked --exact python agents/zzr/reporting/next_batch_label_diagnosis.py`，专项核验`uv run --locked --exact python agents/zzr/reporting/next_batch_label_integrity.py`。既有输出拒绝覆盖。两个evidence同名JSON保留设置/源提交/输入哈希/原始NPZ URI与SHA；原始数组在artifacts/zzr-diagnostics，源码与紧凑证据本地提交。共享v10协议hash07b032f7…、数据hashf3382a02…、原成本、822条团队终态、Champion不变；课程要求文件仍原样未stage。原型诊断之前的成果已在main4452617，本轮新增尚未push/合并。

本轮收尾核验：check_repo.py --require-ready、sync_leaderboard.py --check、git diff --check通过；共享生产代码/配置/协议/成本/Champion与main4452617完全一致，822条既有记录未改，用户课程要求SHA保持3039a07b…且未stage。仅新增reporting诊断，本轮实际验证为穷举数学/RNG检查、完整2880局部更新桥接和独立计数/矩审计，未重跑共享47项套件或远端CI。全部研究进程已结束，目标仍active、未完成，无阻塞。

---

# 当前研究：下一批类别信息诊断已登记，尚未运行（2026-11-30）

从已合并main4452617建立本地codex/zzr-next-batch-labels。目标active，尚无稳定Macro-F1提升。固定6维下一批标签计数/等边际坐标分层及训练侧gate已登记于CONTINUATION末节和configs/next-batch-label-diagnosis.json，代码先提交后执行。合成数学与RNG检查通过，尚无真实诊断结果；仅训练侧验证，不新增开放评价。当前正式390条，保留新16种子211…226未用。

这部分是合并完成后的新增本地研究，尚未发布；原main4452617与所有团队记录、协议、成本、用户课程要求文档保持。下面“未实施设想”和此前发布状态为历史快照。

---

# 现有成果合并发布说明（2026-11-30）

用户最新授权“都合并到main”，本次范围包含研究检查点`89944b4`及其祖先，覆盖此前针对这些现有提交的“仅本地、不push/合并”限制。此前团队整合已在main `79240b1`完成；本次补入跨用户原型识别率的三个提交、诊断证据及核验。远端最终合并状态以PR为准，见[整合说明](../../docs/research-integration.md)。以下本地/未推送字样保留为实验完成时的历史状态。

所有390条zzr终态、ghj原372条和补充60条均保持原内容；共享协议、模型训练、成本和Champion不变。本次仅发布现有成果，不新增正式实验；原型诊断未过门槛的结论不变。用户未提交课程要求文档原样保留。下文下一批类别直方图仍是未实现设想。

---

# 最新本地检查点：跨用户识别率弱正，完整gate失败（2026-11-30）

**目标active，用户已恢复自主研究，尚未得到稳定提升。** 当前分支codex/zzr-cross-client-prototypes，基于整合main79240b1；没有正在运行的实验。正式仍390=384full+6partial，211…226未用，后续新增只本地提交。以下最新结果优先于历史暂停说明。


## 跨用户原型识别率诊断完成（2026-11-30）

源码6d3bf67先提交，三项合成检查（可分情况、排除本人原型、全相同原型tie）通过；真实条件评价已完成exit0。主机制为按其他29用户训练类均值识别本用户数据的等类正确率选人，不用开放身份/标签，也不使用完整当前更新决定选择。

| seed | high主一步开放F1差 | high主F1变化率差 | low控制一步开放F1差 |
| --- | ---: | ---: | ---: |
| 11 | +0.000697548 | +0.009167471 | -0.000328463 |
| 22 | +0.000848916 | +0.012381211 | +0.000308898 |
| 33 | +0.000467880 | +0.006378329 | -0.000119172 |

主三个seed原始差与率差都正，9/12状态率差正且3seed都优于low；但等seed平均原始差只有+0.000671448，低于预登记+.001，完整gate失败。因此停止该固定原始特征、每类单原型、L2识别率规则；不扫距离/权重/原型数/候选池，不将弱正信号写成正式性能提升。生产接口和额外原型收集/下发/评分/服务器费用未实现，仍未知null；即使目前的乐观省略费用条件也未通过完整gate。此为12旧状态下的条件一步效果，不能当作B末F1或新独立种子。

实际统计只用30用户2748训练窗口，180本地类别均值和180排除本人的参考原型；直接平方距离与展开式的逐窗口预测一致。静态统计0神经网络前向/SGD，完整保存六类距离、预测、labels/padding、类计数和分数。主评价4608实际float32聚合模型/4620批量前向模型，训练12695760/开放3691380窗口；36原evaluator/CE参考、9近tie回退，额外参考训练98928/开放35955窗口。1536随机模型结果与旧工件桥接，CE最大参考误差8.51235132382e-09，wall30.6201秒。没有新独立完整B运行，个人正式记录仍390=384full+6partial。

专项核验dc024bb已完成exit0：源码Git blob/全部inputs及raw SHA核对；独立Torch均值与Python fsum重算2748窗口×6类距离（16488项），最大误差1.13686837722e-13；36选择/计费格、1536随机桥接及预设gate独立重建通过。审核0神经网络前向/SGD/新开放评价。共享协议/成本/数据/团队成果与整合main79240b1不变；用户课程要求文件原样保留、未stage。

复现：对应源码运行 `uv run --locked --exact python agents/zzr/reporting/cross_client_recognition_transfer_diagnosis.py`；专项核验 `uv run --locked --exact python agents/zzr/reporting/cross_client_recognition_integrity.py`。evidence同名JSON保存来源、输入和raw NPZ路径/SHA，已完成结果拒绝覆盖。本轮代码及证据只在本地分支codex/zzr-cross-client-prototypes，不推送，不合并，不晋级Champion；目标active，尚无稳定提升。

下一待检验问题（尚未实现或登记gate）：历史模型预测会随全局模型改变而失效，但“某用户下一次4×16私有随机抽样的类别直方图”在该用户未再次参与期间不会因模型变化而改变。原trainer每次仅消费4次torch.randint；已有v8预测代码已采用已选用户完成训练后克隆私有RNG的机制。可考虑仅缓存6维下一批标签计数，代替昂贵且会漂移的模型更新预测；数据来自已选用户，额外克隆/采样/读标签/计数/真实metadata及服务器工作都必须付费，原SGD/RNG不变。

一个值得先反驳的机制是：用最新但不会随模型漂移失效的批次类别组成进行等边际分层，能否减少实际聚合更新噪声，而不是重新偏好某些固定用户或追逐均匀类别先验。与静态标签比例和随机分层比较，先用训练侧真实更新检查噪声×时间，不先看更多开放分数。现有prototype-noise-floor原8流的独立种子公式已定位（20261130+seed*1000000+round*1000+client*10+rep）；若重建未来标签必须核验真实indices/已存更新，而不能只凭公式假定正确。分层选择需保持每客户端条件边际1/5，并计入共同的全体用户小批量均值波动，不能只报相对当前随机总体均值的方差。此处只是下一研究问题，尚无该新算法/结果或正式候选资格。


本检查点git diff --check、check_repo.py --require-ready、sync_leaderboard.py --check均通过；三项合成检查和专项独立审计为本轮实际新验证，未重跑共享47项套件或新CI。所有本轮进程已正常结束，未启动下一类别直方图实验。研究goal保持active，未达到成功门槛，未标记complete或blocked。


以下保留历史交接。

---

# 当前状态：用户恢复研究，目标active（2026-11-30）

从整合main79240b1建立本地codex/zzr-cross-client-prototypes。原390正式记录和全部负结果不变，先检验训练侧跨用户原型识别率；定义、信息时序与完整gate见CONTINUATION末节。尚未运行或得到该诊断结果，不承诺提升。本轮仅本地提交，不push/合并/Champion；旧确认/测试不用。以下暂停和整合说明保留为历史状态。

---

# main整合说明（2026-11-30）

用户已授权合并zzr与ghj的已发布成果。本次整合包含个人源5a42b82与ghj源80810c2；历史记录和共享v10训练/计费不改，科研仍暂停。旧活动按冻结提交复现，见[整合说明](../../docs/research-integration.md)。下文“main未合并”是历史检查点；远端状态以合并PR为准。

---

# 远端发布说明（2026-11-30）

用户已明确授权push现有成果，原先“仅本地”的限制在本次发布范围内解除；研究仍保持暂停。
研究快照 `b7a0486` 已推送到约定的个人分支 `agent/zzr`，源码、配置、390条记录、诊断摘要和报告均在 `agents/zzr/`。
本次补充[成果入口](README.md)。原始数据/模型/大型NPZ工件未随Git上传，仍为本地artifact_uri；共享main、他人分支和Champion未更改，用户未提交课程要求文档完整保留且不stage。
后文的“未push”是当时研究检查点的历史状态，以本条发布说明为当前状态。

---

# 当前交接：本阶段结束，按用户要求暂停（2026-11-30）

**尚无稳定Macro-F1提升。用户最新指示为“本阶段的实验结束后就暂停一下”，本阶段已完成，不继续启动实验。** 分支codex/zzr-control-residual，协议v10不变；390正式记录=384full+6partial，211…226未用。恢复需要用户新的继续指示。


## 延迟同伴反馈阶段完成；依用户要求暂停（2026-11-30）

假设→自己的局部gain可能不能代表对其他用户的帮助，因此用上一轮更新在下一轮不同已选用户训练集上的完整CE收益作历史排序。实现→已选两轮之间独立随机非自身双射、真实双模型download/标量upload、严格r−1来源/r评价/r+1可用；没有改变主SGD、模型、数据或原基线。设置→canonical11/22/33重放，12冻结状态/前32池/后4局部流，主peer gain、同龄own gain信息控制、unpaid random；只训练与开放验证。源码replay 7264a68，transfer b9b602b，都先提交后运行。

| seed | 主一步开放Macro-F1差 | 加真实wire后F1变化率差 | 同龄own控制一步F1差 |
| --- | ---: | ---: | ---: |
| 11 | -0.000379446 | -0.013135026 | +0.000710422 |
| 22 | +0.001626047 | +0.022413494 | +0.000915425 |
| 33 | +0.000596764 | +0.010512982 | +0.000097937 |

结果→主等seed均差+0.000614455，低于预定+.001；seed11原始及付wire率均负，只有7/12状态率差正（要求9），完整gate失败。主在2/3seed超过同龄own控制不能弥补失败条件。结论→停止这个固定单同伴/latest-gain定义；不改匹配、符号、平滑、池或阈值，不进入新正式候选。这是条件一步评价，绝非完整B最终成绩或稳定提升，原390正式记录=384full+6partial保持，211…226仍未启动。

实际通信每参与者新增down30246/up128字节，按原50/10Mbps额外0.00494176模拟秒/轮；每条原canonical轨迹额外wire总和0.71161344/0.70667168/0.70667168秒，仅是固定轨迹工作量下界，不是已执行的候选B末成绩。额外推理、匹配、缓存、复制、codec费用仍未知null；免费wire参考不是可部署结果。3条原轨迹、模型、controls、RNG、曲线、末分数全部精确桥接，433轮原始字节/费用检查与12状态2088潜在接收组合增量检查通过。

工作量→真实重放433轮/10392SGD步，2580同伴反馈，首轮18条缺失有NaN/has_peer标记；5160额外训练前向/472892窗口，24独立functional参考/2086窗口，18次重复canonical开放评价/14382窗口。transfer4608真实聚合条件模型，4620批量前向模型；训练12695760/开放3691380窗口，36原CE/evaluator参考和2近tie回退（另训练98928/开放30362窗口），1536随机模型与旧结果桥接。0辅助SGD/新增独立完整B运行。真实wall replay 88.4913秒、transfer 22.3465秒；两个进程均捕获exit0，不混同模拟预算。

代码与复现→对应源运行 `uv run --locked --exact python agents/zzr/reporting/delayed_peer_replay.py`，再 `uv run --locked --exact python agents/zzr/reporting/delayed_peer_transfer_diagnosis.py`；专项核验 `uv run --locked --exact python agents/zzr/reporting/delayed_peer_integrity.py`。evidence/delayed-peer-replay.json与delayed-peer-transfer-diagnosis.json保存配置/全部输入、源码和NPZ路径/SHA；已完成输出拒绝覆盖。raw位于artifacts/zzr-diagnostics，不提交数据或权重。

下一步→用户明确要求本阶段结束后暂停，故只收尾核验与交接，不开启下一假设、参数搜索、额外种子或正式协议修订。尚无达到主目标的稳定提升，暂停不代表完成。将来若用户恢复，先读本节与HANDOFF，在原强基线/完整计费/原稳定门槛下重新评估研究方向；不重复消费确认/测试，不自动push/合并/Champion。个人代码与证据保留本地提交，用户课程要求文件完整保留且不stage。


最终核验：22e04a1专项审计通过2阶段源码Git blob/全部输入和raw SHA、430轮独立匹配重建、2580条来源/评价记录、360严格历史缓存、36选择及计费格、1536随机模型桥接；用原模型逐条重算5160训练前向/472892窗口，所有peer loss精确相等（最大误差0）。不含新SGD/开放评价。初次审计b9b602b因逐条重复解压NPZ而主动中止（exit1，无终态输出）；仅优化一次性数组读取后重跑成功exit0，中止尝试的实际前向次数/耗时未知null，保留在evidence/delayed-peer-integrity-interrupted.json，不能计成0或混入已完成计数。两阶段研究输出与设置未重跑或改动。

check_repo.py --require-ready、sync_leaderboard.py --check、git diff --check通过；41项共享unittest本次实际重跑全部通过（76.035秒）。生产/共享协议/成本/环境/ghj/390正式记录相对81ac91c无变化，用户docs/course-requirements.md SHA仍3039a07b36cb122086b34390641649c4e5d5fa72f6b01387e314af367dad402c且未stage。没有新的CI、远端写入、push、合并或Champion动作。本阶段以负结果收敛，按用户要求暂停，剩余主目标未达成。


以下保留历史检查点，不代表当前仍在运行。

---

# 最新检查点（2026-11-30：当轮未抽样训练收益诊断失败）

**目标active，仍无稳定Macro-F1提升；本turn有实际代码、训练重放、开放评价和审计进展。** 当前codex/zzr-control-residual/v10，正式390=384full+6partial未变，211…226未用。没有外部阻塞。replay会话6373和审计5430正常exit0；transfer启动响应超时、exec运行时随后替换，之后无匹配进程且完整结果已核实，未重启，未知exit码null。

| 结果 | seed11 | seed22 | seed33 |
| --- | ---: | ---: | ---: |
| 主：历史补集gain，一步开放F1差 | +.000946476 | +.000958876 | +.000117439 |
| 主：F1变化率差 | +.013672983 | +.015709270 | −.000304720 |
| 完整gain控制，一步开放F1差 | +.001057976 | +.001147281 | +.000114008 |

主均差+.000674263不足预登记+.001，第三seed率差负，且3/3未胜完整gain控制；尽管9/12状态率正，完整gate失败。停止固定补集gain，不换主、不改补集/归一化/符号/平滑/阶段。以上只是相同快照下的一步条件结果，不能称完整B新F1或独立种子；未知额外费用仍null。

## 已执行与审计

源码9d6d28c先提交两个阶段。oob_gain_replay真实重放3canonical共433轮/10392实际SGD，2598调用的实际4×16抽样全经observer及私有克隆核对；额外推理不推进真实RNG。模型/logs/curve/server和client controls/私有RNG/policy/末F1完全桥接，360旧完整gain缓存精确匹配。补集来自当轮未抽中的训练窗口，最少23…25、平均约45，所有训练窗口仍按原规则采样；不能称独立验证。已抽中窗口平均gain正、补集平均负，不在SCAFFOLD下直接断言纯过拟合。

replay额外5196训练前向/476160窗口，重复canonical开放评价18次/14382窗口；0辅助SGD，0新增独立完整B运行。逐次indices、前后逐样本loss、掩码计数、历史记录索引都在raw，padding为NaN。gain分解最大误差2.738975e−7。实际wall12.4306秒。

oob_gain_transfer固定12快照/原前32池/后4评价流，共4608实际float32聚合模型；批量训练12695760/开放3691380前向窗口，36原evaluator/CE参考和13近tie回退，参考训练98928/开放39151。1536随机模型与旧数据桥接，CE数值max7.407305e−9。实际wall9.9643秒；该时间不是模拟B。

审计evidence/oob-gain-integrity.json（源1ba5388）通过2源码Git blob/全部输入raw SHA、独立生成10392私有批次及末RNG、2598掩码/收益、360严格历史缓存、36冻结选人格、1536随机模型桥接。没有在审计新增推理/SGD。原生产/共享协议/费用/环境/ghj/390记录相对8b793db未变；用户docs/course-requirements.md原样未stage，SHA3039a07b36cb122086b34390641649c4e5d5fa72f6b01387e314af367dad402c。仅本地提交，无push/合并/Champion。

对应源码依次复现：`uv run --locked --exact python agents/zzr/reporting/oob_gain_replay.py`、`.../oob_gain_transfer_diagnosis.py`；审计`.../oob_gain_integrity.py`。evidence/oob-gain-replay.json和oob-gain-transfer-diagnosis.json保存全部raw位置、SHA、源码、计数，已终态输出拒绝覆盖。

## 下一待检验问题：已选同伴对上一轮更新的评价

尚未实现或登记gate，不是正式候选。自己的局部收益（包括当轮补集）不能自动代表对其他用户的帮助。一个不同的信息机制是：前一完整轮6个更新，各由本轮另一个实际已选用户，在自己的训练集上比较“前轮旧全局模型 vs 该前轮局部模型”的完整CE；用独立一对一非自身匹配，来源轮r−1、评价轮r、只在r完成后可用于r+1选择。只收标量反馈，原主4步训练不变。未选数据、验证标签/身份不得用于选评价者或计算分数。

若检验，需新只读canonical重放和严格时序核验；禁止免费用服务器端全训练数据替代客户端计算。部署需要把两份前轮参数真实附加进本轮下载，额外两次前向、回传和server缓存/匹配/状态复制全部计费。先测真实序列化字节并计不可避免通信下界，再判断是否值得完整测费；当前未知费用不能记0。首轮没有前轮更新必须空值处理，预热及末预算也应按实际工作收费。未来共享接口要单独版本化并重跑受影响对照。原OOB失败不因新方向改写。

主目标/稳定标准不变：canonical最强基线，同B最后完整轮，原3seed→旧6seed→冻结211…226两批8；两批正、总差≥.005、≥12/16正、配对95%t下界>0和完整费用/机制。旧确认/测试不能当新独立验证。本批最终git diff --check、check_repo.py --require-ready、sync_leaderboard.py --check均通过。未重跑旧3专项/41共享回归或新CI，不将工程检查当成效果证据。

以下保留历史检查点。

---

# 最新检查点（2026-11-30：目标对齐与静态散布三项诊断完成）

**目标active，仍未达到稳定Macro-F1提升；本批是实质进展，所有作业正常结束，无运行任务或外部阻塞。** 会话86133、74949、77339均exit0，不重启。分支codex/zzr-control-residual/v10，正式390=384full+6partial仍不变，211…226未用。

| 新诊断 | 源提交 | 关键结果 | 结论 |
| --- | --- | --- | --- |
| soft Macro-F1选择方向干预 | 17a96eb | 一步开放F1差+.000567/+.001608/−.000309；3/3不胜CE方向的F1率 | 固定目标对齐gate失败 |
| 类内训练散布high主选择 | d2b00ec | 一步开放F1差−.000545/+.000415/−.001331；仅4/12率正 | 原高覆盖假设失败 |
| low对照的噪声解释 | 96a6e12 | noise×time比.834/.781/.821；Spearman .397/.371/.324；最差方向cos .801 | 有降噪但偏移均值，完整gate失败 |

low散布对照的一步F1差+.000906/+.000594/+.001276仅为探索性线索，不能替换原high主，也未达到high所登记的平均+.001条件。噪声解释未过gate，不能据此直接晋级正式候选。原soft跨模型相关性失败、CE传递失败、串行anchor失败均保持；不以新目标或符号改写历史。一次条件模型评价不是B末F1，不是新的联邦随机种子。

## 实际工作与核验

soft诊断额外360训练梯度/32976窗口，360独立解析反向maxabs4.853306e−8；3072实际聚合模型，批量前向训练8474832/开放2464116样本，另24原evaluator及6近tie回退共23970开放样本。全部1536随机模型与旧有限步结果精确桥接。wall21.1536秒。

散布统计来自30训练用户180类2748窗口，无神经网络推理；high/low/random实际聚合4608条件模型，批量前向训练12695760/开放3691380样本，另参考训练98928/开放33558；36原evaluator/CE比较，CE最大误差7.407305e−9，6近tie回退。1536随机结果桥接，wall22.7456秒。主训练仍原CE、4×16 SGD；新SGD/完整B独立运行均0。

噪声解释只重用原8流，0新前向/SGD。280小问题组合精确验证一阶/二阶概率与最大设备时间CDF；30概率行和、36 MSE直接二次型/分解通过。有限MC偏差校正分量允许负值且不截断，不能将方向cos当精确总体角度或F1保证。

审计evidence/metric-spread-integrity.json（源5aa918d）通过3源码Git blob/raw/input SHA、180独立协方差迹、60冻结选人格、3072随机模型结果桥接、360梯度及60原evaluator参考追溯。审计无新模型推理/训练。全部原生产、协议、成本、环境、团队ghj、390记录相对20b0f01未变；未知额外本地统计/梯度/消息/选择器费用null，不当免费部署。用户docs/course-requirements.md原样未stage，SHA3039a07b36cb122086b34390641649c4e5d5fa72f6b01387e314af367dad402c。仅本地提交，无push/合并/Champion。

复现：在表内对应源执行 `uv run --locked --exact python agents/zzr/reporting/soft_macro_transfer_diagnosis.py`、`.../activity_spread_transfer_diagnosis.py`、`.../activity_spread_noise_diagnosis.py`；审计`.../metric_spread_integrity.py`。同名evidence保存全部输入/输出路径与SHA，已有结果拒绝覆盖。

## 下一问题未实现：本轮未抽样训练窗口上的局部收益

完整训练集before−after CE gain旧诊断失败，不应直接重试。新的可证伪区别是排除本轮4×16真实SGD抽中的窗口，只对其余训练窗口计算gain，检查即时拟合收益是否掩盖了可迁移信号。74…111训练窗口保证单次至多64不同抽样后的补集非空；所有窗口仍按原规则参与主训练，临时统计掩码不是新的数据划分或独立验证。

需要先登记完整gate/源码，在真实已选本地训练上记录实际indices或克隆原RNG精确重建mask，额外before/after推理只统计训练补集，保留完整gain对照、负值和原始计数；验证真实模型/日志/controls/RNG全轨迹桥接。未选用户只使用历史标量，未来部署需额外推理/消息/缓存计费。该问题尚无代码或结果，不能写成新候选已成立，不按开放用户身份筛人。

正式成功标准保持：canonical同B最后完整轮，原3seed→旧6seed→冻结211…226两批8；两批正、总差≥.005、≥12/16正、配对95%t下界>0、完整费用/机制。旧确认/测试不能重新当独立验证。本批最终git diff --check、check_repo.py --require-ready、sync_leaderboard.py --check均通过；未重跑既有3专项/41共享回归或新CI，检查不替代效果证据。

以下保留历史检查点。

---

# 最新检查点（2026-11-30：进程正常，训练代理路线出现明确瓶颈）

**目标仍active，尚未实现稳定Macro-F1提升。** 最近两个进程已正常完成；会话9325结果完整、会话26265 exit0，不重启。当前分支codex/zzr-control-residual/v10，正式仍390=384full+6partial，211…226未用。没有外部阻塞或等待用户授权。

| 新完成诊断 | 源提交 | 关键证据 | 判断 |
| --- | --- | --- | --- |
| 完整随机锚点先行 | 95f7e20 | 串行时间约+71%；三seed归一一阶率差−.258/−.292/−.258；12/12负 | 固定方案停止 |
| 实际聚合后的训练→开放传递 | 2766d9e | 最丰富训练信息oracle的一步F1差+.000555/+.001689/−.000206；仅6/12状态F1变化率正 | 固定传递gate失败，不能进入正式候选 |

第二项固定旧2×2训练信息选择、前32池和后4更新流；开放标签只测结果，不能选人。实际使用共享float32聚合7680个条件模型，完整30人训练CE与20人开放六类Macro-F1。训练CE下降率在三seed均有正优势仍不足以保证F1；局部一阶代理失效与额外时延是不同限制。这不是全策略不可能性证明，也不是新的完整B实验。没有实现或验证新的候选，不强行把任何消融升级主方法。

本次工作量：串行诊断360完整训练梯度/32976窗口，0新SGD；有限步传递额外训练21137616、开放6145908样本批量前向，另参考训练164880/开放58327样本。60原evaluator/CE对照通过，13近tie回退。wall分别11.9546/34.8516秒；这两种时间是实际执行时间，不是协议B。全部新增信息收费未知null并乐观省略，不能声称可免费部署。

两份审计evidence/sequential-anchor-integrity.json与finite-step-transfer-integrity.json通过：source/raw/input SHA、48+60选择格、72计费/率格、360旧梯度参考、流分离与冻结池。没有在审计重复训练/前向。生产、共享协议、原成本、依赖、ghj成果和390原记录相对377a09b不变。用户docs/course-requirements.md原样未stage，SHA3039a07b36cb122086b34390641649c4e5d5fa72f6b01387e314af367dad402c。仅本地提交，不push/合并/Champion。

复现：分别在对应源运行 `uv run --locked --exact python agents/zzr/reporting/sequential_anchor_feasibility.py` 与 `uv run --locked --exact python agents/zzr/reporting/finite_step_transfer_diagnosis.py`；各同名evidence JSON给出全部SHA与raw路径，已完成输出拒绝覆盖。审计脚本sequential_anchor_integrity.py（源68f5e56）和finite_step_transfer_integrity.py（源1f6293d）。

下一步需重新选择能解释开放Macro-F1的机制，先核查是否真的未被旧实验反驳，不继续增加一阶训练效用的反馈/阶段变体。当前没有已登记的新候选。正式成功标准仍是canonical、同B最后完整轮、原3seed→旧6seed→冻结211…226两批8，均差≥.005、至少12/16正、两批均正、配对95%t下界>0及完整费用/机制；旧确认/测试不得再作为独立验证。不可因本次结果降低门槛或换主指标。

本次最终git diff --check、check_repo.py --require-ready、sync_leaderboard.py --check均通过。60项CE数值对照最大误差8.925517e−9、F1一致；未重跑此前3专项/41共享回归或声称新CI。工程检查不替代科学效果证据。

以下保留历史检查点。

---

# 最新检查点（2026-11-30：串行锚点诊断正常结束，方案失败）

目标active，尚无稳定Macro-F1提升。会话9325已结束，结果完整，wall11.9546秒；不要重启。源95f7e20，证据evidence/sequential-anchor-feasibility.json，raw位置与SHA在该文件。正式390=384full+6partial未变，211…226未用。

固定完整anchor先完成再选5人的最乐观一阶收益率差：11/22/33为−.257897/−.291831/−.258238，12/12状态负；串行轮时约为相同选择并行的1.71倍。尚未收费的额外梯度/上传不能救回负结果。停止固定方案，不换阶段、anchor数或池，也不能把假想并行参照当可部署收益。360训练梯度/32976窗口、360旧首梯度逐字匹配、90阶段计费检查；0新增SGD或独立F1。

下一项准备检验更根本的训练代理到开放验证的传递：固定已有2×2信息选择与独立后4更新流，测实际一次float32等权聚合后的完整训练CE和开放20人Macro-F1。它只作条件机制诊断，不把oracle当策略，不修改共享协议，不读取确认/测试。完整预登记与代码提交后才运行。

用户课程要求文档原样未stage；全部仅本地，无push/合并/Champion。以下保留原历史检查点。

---

# 最新检查点（2026-11-30：三项全局方向信息诊断完成）

**目标active，仍无稳定Macro-F1提升；所有作业正常终态，无运行进程。** 当前codex/zzr-control-residual/v10。正式390=384full+6partial仍不变，211…226未用。本轮有实质进展：3个新预登记诊断、真实训练侧测量/重放、完整证据与审计。会话89417、15523、61862均exit0；审计accbc2f已正常完成，不重跑已终态输出。

## 本批结论

| 诊断 | 源提交 | 关键结果 | 判断 |
| --- | --- | --- | --- |
| 2×2更新/方向信息 | 443c969 | 主rho −.507/−.322/−.414；server方向cos −.064/−.080/.289 | 主失败；替换当前真实方向才一致转正，oracle非候选 |
| 已选局部终点梯度CV方向 | 60be398 | 方向cos .552/.740/.629；rho .307/.327/.255；归一一阶进展+.203/+.178/+.216 | 有局部代理收益但完整方向/排序gate失败，停止固定方向 |
| 固定类协方差摘要当前方向 | f2f1c59 | 方向cos .829/.867/.438；rho .470/.360/.177；归一进展+.269/+.216/+.182 | seed33方向差且排序均不达标；完整gate失败，不切换均值对照 |

新的机制证据：当前方向信息不足确实会限制效用排序。只替换成真实当前全训练梯度（仅oracle）时，历史更新预测的归一进展+.314/+.223/+.401；只换更新保留server方向仍负。该2×2对照严格以前4流构造oracle更新、后4流统一评价，避免有限样本选人/评价泄漏；仍不能将oracle收益当成付费策略或F1结果。

局部终点方向使用前一完整均匀轮的缓存均值+已选新旧梯度差均值；无偏对象是潜在局部终点梯度，不是实际聚合模型的梯度。将此式用于未来偏置选择还需准确inclusion修正，当前未验证。矩摘要保留原5136协方差点/180均值点，不搜rank/点数/阶段；它对当前全局方向的失败不改写先前完整四步客户端预测失败。正的一阶进展与完整门槛分开报告，均未进入正式F1。

## 工作量、验证和复现

- 2×2只重用旧训练侧raw，新增SGD/forward/独立F1均0。
- endpoint额外5196完整训练backward，476160样本；精确重放3canonical、10392实际SGD步，辅助SGD0。全模型/日志/curve/control/RNG/policy/末成绩以及12状态和完整before梯度缓存逐字匹配；重复不算新独立种子。
- moment额外24 NumPy+24 Torch合成梯度pass，127584合成点前向/反向，原训练数据新增forward/SGD0。24数值参考maxabs=1.1920929e−7。
- evidence/direction-information-integrity.json（源accbc2f）通过：3源码Git blob/raw/input SHA、48个split-stream分数/选人重建、48个endpoint/矩方向选人重建、3canonical checkpoint hash。没有在审计重复forward/训练。

在表内对应源使用统一环境分别运行 `uv run --locked --exact python agents/zzr/reporting/utility_information_diagnosis.py`、`.../endpoint_gradient_direction_diagnosis.py`、`.../moment_global_direction_diagnosis.py`。审计脚本`.../direction_information_integrity.py`。所有已有输出拒绝覆盖；完整raw路径/源SHA/计数在同名evidence JSON。

本批最终git diff --check、check_repo.py --require-ready、sync_leaderboard.py --check均通过；这些检查不代替模型训练或效果验证。

生产/共享/协议/原成本/环境/团队ghj/390正式记录相对7416dbf未变；全部新增费用未知null而非免费。未重跑既有3专项/41共享回归或新Ubuntu CI。用户docs/course-requirements.md完整未stage，SHA3039a07b36cb122086b34390641649c4e5d5fa72f6b01387e314af367dad402c。仅本地提交，无push/merge/Champion。

## 下一问题尚未实现：同轮随机锚点反馈

信息获取与时间的可行性先行，不直接改共享协议。一个固定设计是随机12池，先实际选中并完成其中随机锚点，再用它当前完整训练梯度构造 D=mean30旧完整梯度缓存+g_anchor_current−旧g_anchor；在固定当前模型且均匀anchor下，平均D恰为全客户端当前梯度。候选实际只能读这个已选anchor，不能读取其余未选人的当前梯度；离线跨anchor反事实评价必须明确这种信息边界。余11人用旧更新预测与D的效用取5人，仍6人等权、各4步，所有人使用同一轮旧全局模型/server control，不能先把anchor模型聚合。

核心风险是串行时延。最乐观预算也须原服务器工作一次+anchor完整设备down/train/up/RTT+其余5最大设备时间；新增完整梯度、实际额外上传、两阶段selector工作仍须另测收费。若最后预算不足以完成余5，已经执行的anchor工作必须计费或预先保守拒绝，不能回滚后抹去实际开销。初步只检验能否覆盖这一下界，完整gate/源码尚未登记。若通过，才讨论独立新协议与受影响基线桥接；当前不启动第32轮，不认为其已可行。

原成功标准不改：canonical最强基线、同B最后完整轮等客户端Macro-F1，3seed→旧6seed→冻结211…226两批8，两批均正、总均差≥.005、≥12/16正、配对95%t下界>0及完整成本/机制。旧确认/测试不再作独立验证；中期提纲/个人日志同步更新。

以下为历史检查点。

---

# 最新检查点（2026-11-30：三项反馈迁移诊断完成）

**目标active，仍未获得稳定Macro-F1提升；所有作业已终态，无挂起进程。** 当前codex/zzr-control-residual/v10，正式390=384full+6partial不变，211…226未用。上轮为实质进展：新增3个预登记脚本、实际训练重放/额外训练侧测量和完整证据，不是状态复述；没有外部阻塞。会话38688、79355、35129、26365均正常exit0，不重启已终态输出。

| 本批诊断 | 源提交 | 三seed关键结果 | 结论 |
| --- | --- | --- | --- |
| 不重叠control对估计噪声 | e356cdb | 幅度比1.186724/1.028211/1.160624；rho .490952/.288386/.299614；两个早期比>2 | 校准失败，不扫lag或用于旧secant修正 |
| 历史完整经验梯度的标量运输 | 42be3a4 | full MSE/zero=1.690927/1.685147/2.151145；12/12更差；比无运输也更差 | 停止标量secant运输 |
| 单次配对局部CE学习收益 | 4f2d675 | rho −.004894/.020912/−.090434；归一进展率差+.019589/−.039037/−.002860 | 乐观免费也失败，不换符号/归一/阶段 |

不重叠噪声历史每状态至少25/30可用；14个无足够4次参与的用户状态按null保存，不能把初始化零control当实测。失败来自幅度/排序，不是缺失覆盖gate。非重叠端点也不代表FL误差统计独立。

确定性经验梯度是额外已选客户端完整训练backward，不是免费输入；它避免原同一局部更新造成的control/path-anchor噪声耦合，却仍不能支持标量路径预测。原所有control创新/噪声分层失败保持，不因使用更昂贵信息而宣称已修复。

局部gain用同一完整训练集的before−after CE，原4×16训练不变；它与下一次全局等客户端CE一阶贡献几乎无相关。512池随机anchor+top5有非零参与下界但不等权无偏；7/12进展为正，方向cos最小.802122、合计MC-only下界−.092736，不能解释为稳定优化收益。所有新增收费乐观省略也未过gate，未部署两次额外forward。

## 实际工作、验证与复现

- 三诊断各精确重放canonical11/22/33，共9条重复轨迹、31176实际SGD步，均非新增独立F1。每项模型/log/curve/server/client controls/真实RNG/policy及末成绩与原checkpoint逐字一致；12个中间完整状态也精确匹配。
- 经验梯度额外2598次完整训练backward，238080样本；辅助SGD0。局部gain额外5196次完整训练forward，476160样本，另12个等客户端全训练梯度backward、32976样本。噪声校准无额外训练侧梯度/forward。
- evidence/feedback-transfer-integrity.json（审计源38ea861）通过：3个源码Git blob/raw/input SHA、9个checkpoint hash、346个不重叠历史端点重构、12个运输预测/MSE重建、12个utility/池选择重建。原未知费用保持null。
- 生产/共享/协议/成本/环境/ghj/390正式记录相对3bf0941未变，不声称本批重跑既有3专项/41共享回归或新Ubuntu CI。
- 最终git diff --check、check_repo.py --require-ready、sync_leaderboard.py --check均通过；仓库检查不代替训练或效果证据。

各表内源提交执行统一环境：`uv run --locked --exact python agents/zzr/reporting/disjoint_control_noise_calibration.py`、`.../empirical_gradient_transport_diagnosis.py`、`.../local_gain_utility_diagnosis.py`；完整验证脚本`.../feedback_transfer_integrity.py`。已有结果一律拒绝覆盖；raw路径与SHA见同名JSON，模型/数据仍原锁定环境。

## 下一独立问题：效用排序的信息瓶颈

尚未实现/预登记完整gate。利用现有三个训练侧raw做固定2×2对照，主信息只能是已选历史完整梯度−当前ci与当前server control方向；分别替换成当前训练全局梯度、真实条件更新的组合仅作oracle解释。这不同于旧head-only utility与本批局部gain，不改旧结论，不把oracle当选择器。

必须分离oracle构造和评价：原8个独立流前4个只能构造oracle更新，后4个评价全部四格；不能用同一8流选人再报其收益。已选历史梯度与server方向也是未部署/未测完整费用的信息接口；即使训练侧gate通过，仍须完整费用与新协议/基线桥接，不能直接宣称正式收益。暂不启动第32轮，先确定何种信息真正不足，避免继续堆单标量评分。

稳定主标准与canonical最强基线不变：原3seed→旧6seed→冻结211…226两批8，要求两批正、总均差≥.005、≥12/16正、配对95%t下界>0及完整成本/机制复核。旧确认/测试不重用作独立验证。仅本地提交，无push/merge/Champion。用户docs/course-requirements.md仍未stage，SHA3039a07b36cb122086b34390641649c4e5d5fa72f6b01387e314af367dad402c；原课程要求文件完整保留。

以下为历史检查点。

---

# 最新检查点（2026-11-30：八项历史反馈机制诊断全部结束）

**目标active，仍未获得稳定Macro-F1提高；无运行进程。** 当前codex/zzr-control-residual/v10。正式仍390=384full+6partial，全complete；第31轮后没有新增正式F1，211…226仍未用。本批八项均先提交代码/gate后执行，全部负结果保留。已退出会话23469、53974、29055，不要重启已终态脚本。

## 本批结论

| 新增诊断 | 源提交 | 关键证据与结论 |
| --- | --- | --- |
| full control −.5创新 | 92b26cb | MSE/zero=1.019/.965/.876；失败 |
| 静态训练标签互补 | 0e9967e | 乐观variance×time/uniform=.998/1.028/.932；失败 |
| 历史模型位置secant | eebc949 | 12/12状态预测更差；失败 |
| 锚点/control共享噪声 | 7254408 | 360固定状态验证负耦合公式；解释通过，非新候选 |
| 历史dispersion/4 | dfbc61f | 噪声总量比3.723/4.862/4.866；校准失败 |
| 四步梯度噪声分解 | e5bd0cd | 当前proxy仍4.619/4.350/4.616倍；负步间相关为主要来源，解释通过 |
| 半平方历史control变化 | e0859d8 | 总量比1.040287/1.033825/1.021500，Spearman .637820/.524917/.566852；原校准gate通过 |
| 6层×5人公平噪声分层 | 2352a8b | 即使省略新增费，对uniform=.997940/1.002248/1.008815，对RMS均>1；失败 |

新信息：control差可粗粒度估计噪声，但不等于选择有效。每人边际1/5不变时，平均所选局部噪声严格为Σ Var(u_i)/(30*6)，不受分层影响；36个实际状态/模式核验，完整更新代表性和轮时也未改善。停止固定噪声分层，不调层数或将其改为有偏低噪声优先来绕过失败。旧secant/full创新均值预测仍失败。

四步分解实际重放2880条既有局部独立流、11520 SGD步，2880最终更新逐字一致，wall212.3678s；它们不是新的独立流或联邦种子。噪声分解的有符号贡献会>1或<0，不是概率或普遍因果比例。其余两个最新诊断无新SGD/数据前向。原前两次canonical重放各433轮/10392步独立计数，均精确桥接；所有未选当前数据只作离线训练侧目标。

## 复现与证据

在表内对应源提交，用统一环境执行 `uv run --locked --exact python agents/zzr/reporting/<script>.py`。最新三脚本分别local_noise_decomposition.py、control_difference_noise_calibration.py、control_noise_strata_diagnosis.py；此前五个脚本与JSON同名（连字符换下划线）。已有输出拒绝覆盖，不能将重放冒充新独立样本。raw仅在artifacts/zzr-diagnostics，完整SHA/输入/工作计数在同名evidence JSON。

- 前七项完整source/raw/input核验：evidence/historical-feedback-diagnostic-integrity.json；其脚本historical_feedback_integrity.py拒绝覆盖原审计。
- 第八项和前七结果SHA复核：evidence/control-noise-strata-integrity.json，13个输入、36个噪声不变/速度分布枚举通过。
- 本批最终git diff --check、check_repo.py --require-ready与sync_leaderboard.py --check均通过；它们是仓库完整性检查，不替代训练/性能验证。
- 生产策略、共享核心/协议/原成本/环境、团队ghj与全部390正式记录相对8be81ec未改。本批为reporting诊断，不声称重新执行R31已有3专项/41共享回归或新Ubuntu CI。
- 仅本地提交，无push/merge/Champion。用户docs/course-requirements.md完整未stage，SHA3039a07b36cb122086b34390641649c4e5d5fa72f6b01387e314af367dad402c。

## 下一步仍未验证

通过粗校准的二阶信息是否能在不与当前拟合对循环依赖的条件下使用：先检验更早历史噪声估计的可迁移性及跨访问依赖。不能用同一control delta同时估计信号与噪声并宣称完成去偏；新估计器与完整gate尚未登记，不直接改旧secant或启动正式第32轮。当前没有外部阻塞。

主基线仍canonical SCAFFOLD。稳定提升门槛保持原3seed→旧6seed→冻结211…226两批各8；两批正、均差≥.005、≥12/16正、配对95%t下界>0，完整成本/机制检查。旧确认/测试已消费，不重用作独立验证；新数据泛化仍需另行登记。中期提纲与研究日志已同步，工程/机制证据与F1结论严格分开。

以下为历史检查点。

---

# 当前检查点（2026-11-30：R31后历史反馈诊断）

**目标active，未获得稳定Macro-F1提升；五项新增诊断已完成。** 正式仍390=384full+6partial；无新增独立性能种子。固定历史噪声校准已终态，原会话12075已正常退出。后续四步局部噪声分解源码/完整gate即将提交后执行，当前尚未运行。

| 诊断 | 源码 | 关键证据 | 判断 |
| --- | --- | --- | --- |
| full control固定−.5创新 | 92b26cb | MSE/zero=1.019287/.965491/.876088；6/12更差 | 失败，不换维度/系数 |
| 一次静态训练标签互补 | 0e9967e | 即使免费，variance×time/uniform=.998234/1.028098/.932126；对speed-only均>1.11 | 失败，不部署标签摘要 |
| 历史模型位置secant运输 | eebc949 | MSE/zero=1.017371/1.033965/1.005277；12/12更差 | 失败，不调clip/阶数 |
| 锚点/control噪声耦合审计 | 7254408 | 360例负协方差，公式最大误差9.326e−10 | 解释审计通过，不是新候选成功 |
| 上次梯度dispersion/4校准 | dfbc61f | 对当前噪声3.723400/4.862434/4.866018倍 | 校准失败，不能事后缩放 |

前两次实际canonical重放各433轮/10392步，均与原12状态及完整终态精确桥接；不计新独立训练证据。其余只重用原训练侧工件，所有未选当前梯度仅作离线诊断目标，不免费提供给selector。原失败及全部raw保留。三seed稳定门槛、原B和唯一主指标均不变，211…226未用。

下一执行 `uv run --locked --exact python agents/zzr/reporting/local_noise_decomposition.py`：重放固定2880条独立诊断流、11520实际SGD步，用只读hooks分离噪声负相关/均值路径漂移/历史误差，并要求2880原更新逐字一致。它是重复诊断，不新增独立流或正式F1。完整预登记见CONTINUATION末段；费用未知，不授权新selector。已有输出拒绝覆盖。完成后运行 `.../historical_feedback_integrity.py` 核验本批所有源码/raw/input SHA和不变项。

当前未更改共享核心/协议/原成本/生产策略/团队成果/历史正式记录；仅本地提交，不push、merge或Champion。用户docs/course-requirements.md仍未stage，SHA3039a07b36cb122086b34390641649c4e5d5fa72f6b01387e314af367dad402c。R31的3专项/41共享测试和390记录全审计作为已有验证保留，不声称本批诊断重新跑过这些测试。

以下保留历史检查点。

---

# 最新研究检查点（2026-11-30：第31轮等价实现优化）

**目标active，仍未获得稳定Macro-F1提升；R31的12/12 full已完成，所有审计已结束，无运行进程。** 当前codex/zzr-control-residual/v10。累计390=384full+6partial，全complete；新211…226未用。正式源39e06b4，策略/正确性685361e，完整费用16132a8。

## 结果与结论

| 方法，11/22/33 | Macro-F1均值 | 相对强canonical | 正差数 | 平均完整轮 |
| --- | ---: | ---: | ---: | ---: |
| canonical SCAFFOLD | .901603804 | 0 | — | 144.333 |
| compact joint，主，228server/19local | .901403514 | −.000200290 | 1/3 | 117.333 |
| compact random，同费控制 | .899303135 | −.002300669 | 0/3 | 110.000 |
| compact joint，原355server/19local控制 | .900762374 | −.000841430 | 1/3 | 110.667 |

主配对95%t描述区间[−.010118890,.009718311]。真实工程节省使同算法多6.667轮、F1+.000641140，仍未超canonical。未过原3seed扩展门槛：停止该固定候选扩种子/费用搜索，保留等价优化helper作为工程成果，不用对弱随机的差额宣布成功。原R26负结果和355账单不改。

## 新代码、测量和验证

agents/zzr/compact_forecast_policy.py：一次矩阵分区求5组设备最大/次大值，替代逐组Python循环；Gram运算/排序/tie/50步cap完全不变。MT19937 625整数状态用固定u32le/base64纯文本保存，减少deepcopy逐元素工作，保留版本/索引/Gaussian缓存和JSON兼容；真实RNG不改。只新增个人类和runner注册，无共享核心/协议/模型/SGD/聚合/预算变化。

- 开销分解ba483c6：2790对选择/完整policy终态精确一致；新训练/推理0，真实时序存forecast-overhead-v1.json.gz。
- 60个真实cache/tie/mode分组及完整objective trace逐字一致；3条原R26完整重放111/109/112轮模型/controls/privateRNG/log/curve/F1/账单完全一致，语义policy解码后也相等。这些不是新增独立种子。
- 新3项个人测试20.784s、共享41项76.467s通过，含JSON恢复、真实7→10续跑、预算回滚和增费只改时间。
- 3缓存joint完整新/旧均值比.774692/.783634/.767719；完整最大新工作.0050583s+继承codec.0036738s=.0087321s，冻结228单位=.008800799982964236s/轮。两模式及5warmup全费。原local19及真实上传1852bytes/client增量不改。测量独占，无删慢点/重复测量；AMD/Intel差异与非硬延迟包络局限保留。
- 正式6个canonical/原费全状态桥接、9候选逐轮24主SGD+24辅助head、真实消息/完整费用重建通过（误差0）。主与原费的共同轮选择/loss/字节/工作日志一致，未额外声称保存了中间模型tensor。
- 全390条audit通过，0incomplete/0failure。完整源码Git blob、raw/input SHA、用户文档核验见evidence/r31-diagnostic-integrity.json；专用正式审计compact-forecast-integrity.json。

## 复现与下一步

对应39e06b4：`uv run --locked --exact python agents/zzr/run_study.py agents/zzr/configs/round31.json`。已终态不覆盖；新重训先用reporting/prepare_replay.py登记新ID并提交。汇总`uv run --locked --exact python agents/zzr/reporting/continuation_summary.py r31-compact-forecast-v1`。最新正式结果见CONTINUATION_RESULTS.md，个人日志、完整预登记及中期提纲同步更新。

下一问题尚未实现/登记完整gate：完整3526维control估计是否存在可预测的相邻访问噪声回归。原−.5创新只检查6维bias/实际单流/round>50且已失败；不能覆盖其负结果。若检验新full主问题，应先用固定12状态×8独立流及历史only控制变化，head/bias只作解释对照，不扫描系数或挑维数。诊断数据只用于评价，不能免费传给新selector。先证据后实现，不继续单靠计算提速追末轮F1。

稳定门槛不变：先原3seed→旧6seed，值得保留再冻结211…226两批8新开发种子；两批正、均差≥.005、≥12/16正、配对95%t下界>0，并有机制/完整成本复核。旧确认/测试不重用作独立验证。仅本地提交，无push/merge/Champion/新Ubuntu CI。用户docs/course-requirements.md始终未stage，SHA3039a07b36cb122086b34390641649c4e5d5fa72f6b01387e314af367dad402c。

以下为历史检查点。

---

# 最新研究检查点（2026-11-30：R30后冷却与噪声诊断）

**目标active，未得到稳定Macro-F1提升；所有作业已完成，无挂起进程。** 当前codex/zzr-control-residual/v10。正式仍378=372full+6partial，全complete；R30本地结果检查点ca15c19。最新正式主reverse平均.899282277，对canonical .901603804，差−.002321527；负结论不变。新开发种子211…226未用。

| 本批新增 | 源提交 | 关键训练侧证据 | 判断 |
| --- | --- | --- | --- |
| 排除上一轮六人，在24人中均匀取6 | 1c24a20 | 中心化控制误差比.994612/.996162/.990683；完整更新MSE比1.016080/1.073735/1.084007 | gate失败，不正式跑或扫冷却长度 |
| 均匀池12按历史低梯度离散度选6 | 90e7c33 | 完整MSE×time比.912135/.811988/.791961；方向进展/秒比.744687/.835837/.870204；4/12方向cosine<.95 | gate失败，不正式跑或挑控制 |

两诊断均先提交源码/gate再执行，只复用已有训练侧12状态×30人×8独立更新和已选历史，无新SGD、数据前向、开放/保留集评分或正式性能行。完整JSON在evidence/one-round-cooldown-diagnosis.json与dispersion-only-diagnosis.json；两源及全部输入SHA核验通过cooldown-dispersion-integrity.json。固定状态代理不是长期轨迹或F1证据。

冷却的96个原float32 option II重建与12个age==1/上一轮集合精确一致；选择概率/随机刷新中心化误差小总体枚举通过。低离散度的有限MC均方误差修正经完整异方差分布枚举验证；134596个非零概率cohort核验rank边际；6条原实测计费逐轮重建。旧50server/4local-per-step费用只作参考，新selector费仍null；不计成已经优化的真实新账单。

复现：在对应源提交执行 `uv run --locked --exact python agents/zzr/reporting/one_round_cooldown_diagnosis.py` 或 `.../dispersion_only_diagnosis.py`，已有输出拒绝覆盖，引用原始输入由JSON SHA定位。全部正式378 audit沿用R30已通过版本，不声称两诊断重跑整个41测试；核心/协议/模型/SGD/预算/旧成本未变。

下一问题（尚未实施/登记完整gate）：完整分析既有预测选择器耗时，寻找能保持同更新次数下精确选择/模型轨迹的实现优化。有明确测量和完整收费、恢复/回滚、精确桥接之后才登记新同B正式对照，不改旧实验账单、不改已失败统计门槛。若不存在足够实测开销空间，保留否定结论而不是虚构降费。

所有代码/记录仅本地提交，无push、merge、Champion晋级或新Ubuntu CI。用户docs/course-requirements.md仍未stage且SHA3039a07b36cb122086b34390641649c4e5d5fa72f6b01387e314af367dad402c不变。当前无外部阻塞，下一步可以自主执行。

以下为历史检查点。

---

# 最新研究检查点（2026-11-30：第30轮倒序覆盖调度）

**目标active，仍没有稳定Macro-F1提升；R30的12/12 full已完成，无运行进程。** 当前codex/zzr-control-residual/v10。累计378=372full+6partial，全为complete。原新211…226未用；正式源提交**8dd8742**，费用源4ec609c，所有源码/配置/费用均先提交后运行。

## 本轮结果与判断

| 方法，11/22/33 | Macro-F1均值 | 相对canonical配对差 | 正差数 | 平均完整轮数 |
| --- | ---: | ---: | ---: | ---: |
| canonical SCAFFOLD | .901603804 | 0 | — | 144.333 |
| reverse：第二覆盖周期倒序，主候选 | .899282277 | −.002321527 | 1/3，另1持平 | 141.667 |
| repeat：第二周期同序 | .900013672 | −.001590132 | 1/3，另1持平 | 141.667 |
| fresh：每周期重新随机 | .893000383 | −.008603421 | 1/3 | 142.333 |

reverse配对差依次−.010071938、0、+.003107356；描述性3seed配对95%t区间[−.019436058,.014793003]。它也比同序消融均值低.000731395；不支持倒序抵消机制改善当前同预算F1，停止固定倒序方向，不扩6/16seed，不把其他消融改成主候选。不是证明所有反序方法普遍无效。

reverse参与次数CV=.016228，对canonical .156782，覆盖确实更均衡但F1没有提高。三模式按完整实测统一26原Oort单位=.0010035999980573251s/轮，含5轮warmup；无额外客户端计算或消息，真实4×16SGD、MLP、等权聚合、数据、B/原费用系数均不变。借鉴FlipFlop仅是选择顺序假设，二次函数理论不移用到本MLP/SCAFFOLD。

## 验证与复现

- 3项新个人测试18.702s通过：两周期覆盖/精确倒序及同序配对、JSON恢复、真实9→17续跑、边界预算回滚、费用增大不改实际模型/字节。41项共享回归71.150s通过。
- 3个canonical与R29同协议模型/log/curve/control/私有RNG/成绩/计费精确一致；9条候选每轮24真实SGD、真实字节与原基线一致，计费重建误差<1e−12，全部完整覆盖周期和checkpoint选择器状态核对通过。见evidence/flipflop-integrity.json。
- 审计首源8f60eab误将累计steps/bytes当单轮量而失败；9d28f6e仅修审计取相邻差，再验证成功，原记录/工件/训练源码不改。失败原因完整保留。
- 对应8dd8742运行 `uv run --locked --exact python agents/zzr/run_study.py agents/zzr/configs/round30.json`。旧终态拒绝覆盖/重复计数；新重训用reporting/prepare_replay.py登记新ID。
- 汇总 `uv run --locked --exact python agents/zzr/reporting/continuation_summary.py r30-flipflop-v1`；完整audit用reporting/flipflop_audit.py（已有输出拒绝覆盖）和audit_continuation.py。所有真实rounds/config/模型/ZIP SHA随runs记录可定位。

## 本轮前置诊断也已结束

8884a78：全预测漂移成分，head替换/stale=.524933/.491742/.373793但仅1seed优于hidden，主head-only gate失败。360 fresh更新与旧真值、72实际已选更新、3canonical桥接精确；1800额外minibatch shadow/7200SGD。

98f1433：固定N/k=5、以旧server control外推全局位置的预测全部变差，MSE/stale=1.773453/1.874113/1.685892，12/12负；720shadow/2880SGD与360fresh交叉工件核对，无新独立性能行。

3925742：全客户端greedy herding组成五轮，prefix energy/random=.494983/.555822/.572410，但对原joint=1.043190/1.036715/.990862，完整gate失败；0新增训练/推理，不因较弱random结果宣称性能收益。该helper未部署到任何正式策略。

以上三诊断与费用测量的源码及raw/input SHA通过evidence/r30-diagnostic-integrity.json核验。原历史负结果、ghj372条、全部旧分支及Champion保留，原环境/共享核心/数据/成本不变。

## 下一问题（尚未实现）

五轮/十轮完整覆盖虽改善计数均衡，不能据此认为越长无放回越好。可先检验一个不同的最小时间约束：**仅排除上一轮六人、在剩余24人中均匀取6**，是否真的减少重复刷新近期控制的浪费。下一步先用现有12状态×30用户×8独立流与完整训练梯度做训练侧反事实，比较刷新后中心化控制误差；具体gate尚未登记，不能直接正式跑或搜冷却长度。这个问题只是未验证假设，不改变已失败的FlipFlop/固定周期结论。

原筛选及冻结新16seed门槛不变：强canonical、同B配对，旧6seed之后新211…226两批8，均差≥.005、≥12/16正、两批正、95%t下界>0；旧确认/测试不重新访问。个人日志、CONTINUATION/CONTINUATION_RESULTS、中期提纲已更新；无push/merge/新Ubuntu CI。用户docs/course-requirements.md始终未stage，SHA3039a07b36cb122086b34390641649c4e5d5fa72f6b01387e314af367dad402c。目标未完成，无外部阻塞。

以下为历史检查点。

---

# 最新研究检查点（2026-11-30：类内信息与历史预测）

**目标active，仍无稳定Macro-F1提升；本批四项诊断全部结束，无运行进程。** 当前codex/zzr-control-residual/v10；共享模型/SGD/预算/成本未变。正式仍366=360full+6partial；最新正式R29主.900177673，对canonical .901603804，差−.001426131、1/3正。新211…226未用。

| 源提交 | 本批新增可运行诊断 | 证据及判断 |
| --- | --- | --- |
| cd7fffa | covariance_path_diagnosis.py：每类完整二阶矩的固定对称点 | MSE/zero .990104/.768725/.771384；未过gate，停止固定二阶摘要 |
| a41ac66 | empirical_path_diagnosis.py：当前完整训练经验分布四步oracle | MSE/zero .183032/.207296/.189474，通过解释gate；离线oracle不是合法免费策略 |
| 9be008a | expected_path_staleness_diagnosis.py：已选用户上次参与时的完整经验预测 | MSE/zero .501613/.554496/.553741，均未过.5；停止此固定历史条件均值预测 |
| 9e74b2c | conditional_mean_cost_bound.py：均值选择器的费用包络 | 理想variance*time比.5670/.5121/.5339，仅估计的乐观参照，不是F1或可部署方法 |

所有数字的zero是中心化客户端完整3526维更新恒零预测；目标来自同一预先固定8独立诊断流，非新联邦种子。主要新机制证据：完整经验分布+四步非线性可以预测条件均值，而类均值/协方差丢失信息；一旦用上次真实参与时的状态，误差约扩大2.67–2.92倍。不能把这些误差比解释成F1收益。

数值对照：covariance360例maxabs≤1.20e−7，empirical360例≤1.20e−7，stale90例≤8.94e−8；两个重放诊断各3canonical全状态/日志/曲线/控制/RNG/F1精确一致。covariance NumPy1440+Torch1440辅助步；empirical同为1440+1440；stale2598次NumPy四步=10392辅助步、另2598次完整梯度线性参照及90次Torch四步=360辅助步。无新真实minibatch探测、无新独立F1行。真实wall/CPU、原始NPZ URI/SHA和完整计数在对应JSON。

费用包络假设客户端边际均为1/5且选择器不知未来minibatch：同客户端随机分量不可由均值分组消除；另乐观允许组间均值完美抵消和最优tier纯组平均最大倍率7同时成立。390 float32仅payload的上传下界下，达到.8 proxy的本地reference额外秒数上限估计为.003189/.004429/.003907，尚未扣任何实际server附加费。这些理想条件可能互不相容，不能充作实测成本或准确率上界；未证明研究空间为零。

## 下一步与恢复

下一项先登记**旧全局模型的输出头、隐藏层与server control漂移**的成分诊断：复用原实际下一次minibatch更新，在固定12状态上逐项更新预测输入，判断是否有值得做廉价服务器补偿的成分。只读当前公共模型/已付费历史；离线oracle项不得直接部署。该诊断尚未编写/登记完整gate，不能写成已完成或有提升。它与已失败的期望路径不同，考察已选用户克隆下次私有RNG的完整预测为何陈旧；不重开旧同费/full路径门槛、不调启用阶段。先有机制证据再测完整费用和正式比较。

在对应源码提交运行 `uv run --locked --exact python agents/zzr/reporting/<上表脚本>`；已有JSON/NPZ拒绝覆盖。四源精确Git blob及全部引用SHA核验见evidence/moment-staleness-integrity.json。正式复现仍按run_study.py及冻结round29.json，新ID需prepare_replay.py。

原三轮RESULTS.md、正式逐轮CONTINUATION_RESULTS.md保留；本批完整预登记与结果在CONTINUATION.md，个人日志RESEARCH.md与中期提纲MIDTERM_OUTLINE.md已更新。历史62个人/41共享测试是先前主训练版本结果，本批报告脚本用上述数值/桥接验证，不声称新Ubuntu CI。

用户docs/course-requirements.md仍未stage，SHA3039a07b36cb122086b34390641649c4e5d5fa72f6b01387e314af367dad402c。所有源码/证据仅本地提交；ghj成果/历史记录/Champion保留，无push/merge/确认测试访问。当前目标并未完成，也无外部阻塞。

以下为历史检查点。

---

# 最新研究检查点（2026-11-30：训练迁移与原型诊断）

**目标active，尚无稳定Macro-F1提升；本批实验已结束，无运行进程。** 当前codex/zzr-control-residual/v10。正式366/366（360full+6partial）不变，最新正式仍R29源643a26f：主.900177673，对canonical .901603804，差−.001426131，1/3正。

## 本批实际新增工作

| 源提交 | 诊断 | 结果 |
| --- | --- | --- |
| bdf08b2 | 固定六类支持上界 | 20开放用户六类齐全，train/open差不是缺失类；类3/4占剩余短缺56%–59% |
| 0f4d07c | 跨客户端平方风险方向 | 付费进展速率归一化差−.2185/−.2777/−.0722，失败 |
| 0e74be0 | 当前模型六类均值head梯度 | head MSE/zero约.4，但single-stream full方差×时间1.041/.775/.743，失败 |
| 24687a6 | 把不可预测噪声加入时间目标 | 独立8块MC full方差×时间.888/.825/.848，方向一致但未达原≤.8 gate，失败 |
| 9863332 | 完整四步服务器原型预测 | 360例数值maxabs1.19e−7，full预测MSE/zero1.159/.888/.941，失败 |

风险诊断首源ff4c04d因括号语法错误在数据读取前退出；修复并提交0f4d07c后执行，原失败说明保留。没有正式失败或新增F1行。

risk额外360真实local/1440SGD、4620诊断模型/12695760训练前向；noise-floor额外2880真实local/11520SGD，独立私有诊断流，未推进真实训练RNG；path NumPy1440+Torch1440辅助原型梯度步，不改真实模型。完整计数/真实wall CPU/原始NPZ hash在各evidence。数值正确与性能有效明确分开。

五源脚本和提交逐字节一致，raw SHA完整，见evidence/prototype-diagnostic-integrity.json。当前应先保存/读取这个新检查点，不重跑已有guard保护结果、不等待旧session。原62个人/41共享回归仍是先前已通过，本批仅reporting脚本，无主训练变更；仓库check与派生视图另作检查，不把它们当科学正结果。

## 下一研究问题及边界

已失败的mean-only/raw/noise-floor方案停止；没有可直接进入正式比较的新候选。下一可证伪问题是：类内变化是否导致六个均值无法近似完整非线性更新。可以研究训练类条件均值+协方差的确定全有效秩对称cubature（不扫秩/点数/步数），但尚未实现或登记完整gate。先检验预测和真实成本可行性，再决定是否值得提出新接口。一次性统计/上传、server当前模型和controls以及额外计算都不能免费。旧数据划分、主训练、聚合、B与成本不改。

扩种子规则不变：原最强SCAFFOLD；3seed筛选后旧6seed，再冻结新211…226两批8seed，均差≥.005、≥12/16正、每批正、配对95%t下界>0。211…226未用，旧确认/测试不访问，不能把训练代理或MC重复当独立验证。

全部源码和记录仅本地，用户docs/course-requirements.md未stage且SHA3039a07b36cb122086b34390641649c4e5d5fa72f6b01387e314af367dad402c；ghj372条与Champion保持，无push/merge/新Ubuntu CI。原三轮RESULTS.md，持续CONTINUATION.md/CONTINUATION_RESULTS.md，MIDTERM_OUTLINE.md仍为中期入口。

以下为历史检查点。

---

# 最新研究检查点（2026-11-30，R29后诊断结束）

**尚未稳定提高Macro-F1，goal active；当前没有运行中的实验进程，也无外部阻塞。** 分支codex/zzr-control-residual/v10；正式366/366（360full+6partial），最新正式R29源643a26f：high .900177673，canonical .901603804，差−.001426131、1/3正。原三轮与所有后续结果/源码完整保留；不得用诊断代理替代主指标。

## 本检查点新增证据

| 诊断源 | 问题 | 实测结果与决定 |
| --- | --- | --- |
| bd4938f | 扣除固定模型噪声后的控制刷新 | excess/raw .9326/1.0127/1.0047；gate失败 |
| f6f532d | +1上次预测误差记忆 | 校正/raw MSE2.3316/2.4610/2.3367；拒绝 |
| b200df7 | 对角曲率加权forecast分组 | 损失波动×时间比.9834/1.1165/1.0724；5/12点改善，拒绝 |
| 8ed2d82 | 12池直接均值匹配 | 误差下降但方向cos最低.8168、4/12<.95；拒绝有偏版本 |
| b4b4ab7 | 12池互补随机化 | 严格1/5边际，但相对paid joint1.4958/1.3788/1.2916；拒绝 |
| 49ba587 | 同19单位费用的完整NumPy预测 | 90例数值maxabs2.98e−7、状态/RNG不变；保守58单位，费用gate失败 |

这些不是新的正式F1运行。六项源代码与提交逐字节一致、所有raw工件SHA核验通过，见evidence/post-r29-diagnostic-integrity.json。完整记录CONTINUATION.md及各evidence JSON。离线训练/推理、候选枚举和重放数量在各JSON分别记录，不并入独立种子。

## 恢复与后续边界

本批已结束，不能继续等待旧session或重跑guard保护脚本。当前没有已通过诊断、可直接投入正式比较的新候选。下一步需要重新定位训练样本效率与开放泛化的限制，先登记可证伪机制及最小诊断；不自动重开已失败的池大小、阶段、误差系数、曲率或费用重测网格。新的方向仍由本代理自主决定，不需要用户逐次确认，但不能承诺一定产生正结果。

所有旧停止规则和最强baseline不变；若新候选达到原3seed筛选门槛，再扩旧6seed、冻结后使用尚未运行的211…226两批8seed。稳定门槛均差≥.005、至少12/16正、两批各正、配对95%t下界>0；仅说明同一开放数据训练随机性，不是独立数据验证。旧确认/测试无新访问。

运行旧正式配置须先切其源码；原ID只跳过，新重训用prepare_replay.py新ID并提交。本批诊断复现也先切表中源，然后运行相应reporting脚本；输出已有会拒绝覆盖，应在独立复现输出位置登记新诊断，不能删除原证据。大raw工件在artifacts/zzr-diagnostics，sha在evidence。

原uv锁/训练规则/模型/数据/B/原成本不改，ghj372条/Champion保留；用户docs/course-requirements.md仍未stage，SHA3039a07b36cb122086b34390641649c4e5d5fa72f6b01387e314af367dad402c。只本地commit，无push/merge/Champion；无新Ubuntu CI。先前62个人/41共享回归仍为历史已通过状态，本批只新增离线诊断脚本，没有改主训练或正式策略。

以下为历史检查点。

---

# 最新诊断检查点（2026-11-30）

噪声校准已完成且失败，源bd4938f：刷新后误差比.9326/1.0127/1.0047，MC-only下界−.0378。新增720离线local/2880步明确计数，不是新增正式F1；正式366/366、尚无稳定提升不变。

下一步已提交forecast_error_memory_diagnosis.py及CONTINUATION预登记：只复用旧head预测/真实control增量，检查固定+1上次预测误差能否在三个seed全范围降低≥10% MSE且两阶段都不退步；未执行、无新F1策略。仍不降门槛、不消费确认/测试、不push。用户课程文档保留未stage。

以下为历史检查点。

---

# 最新检查点：第29轮完成，366条审计通过（2026-11-30）

仍未稳定提高Macro-F1，goal active。当前codex/zzr-control-residual/v10；R29源643a26f，18/18完成。累计366=360full+6partial，全量审计通过，新增确认/测试0、新16种子211…226未用，无push/merge/Champion。ghj372条完整继承，用户课程文档仍未stage、SHA不变。

R29主high均值.900177673，对canonical .901603804差−.001426131、1/3、104轮；low−.012877925、age−.000434371、random−.001852598。高残差相对同费random仅+.000426467，不能替代canonical。6基线完整轨迹/controls/RNG精确桥接，12候选逐轮费用重建误差0，四臂预热5轮一致；主CV .483819对random .199913，真实训练轮数104对canonical144.333。server93/local42/真实额外384bytes/轮均保持，0辅助SGD。

中心化控制误差审计源d10c0f8：canonical反事实方向仍改善，但候选自己末状态high/random中心化误差=.5143/1.3499/1.5572，两seed更差，拒绝为该版本重新测费优化。450额外完整训练梯度推理/41220训练前向、SGD0、无新开放推理。已有62个人/41共享测试通过，未有新Ubuntu CI。

下一步已登记control_noise_calibration_diagnosis.py：重放原R29 high三轨迹，离线采集上次已选时固定模型梯度噪声，用excess=残差−方差/(4×16)；每末状态30人×8真实未来随机流块，共720离线local/2880步，评价刷新后中心化误差。严格gate见CONTINUATION.md；尚未执行/没有新策略或F1结果。任何新统计将来都必须真实收费并新协议，不改变当前原费用。

复现源643a26f：uv run --locked --exact python agents/zzr/run_study.py agents/zzr/configs/round29.json。旧ID不覆盖，新重训用prepare_replay.py登记新ID并提交。完整表CONTINUATION_RESULTS.md，逐轮日志CONTINUATION.md，原三轮RESULTS.md，中期提纲MIDTERM_OUTLINE.md。

以下为历史快照。

---

# 最新执行点：第29轮18行待启动（2026-11-30）

当前codex/zzr-control-residual，v10 hash07b032f7d340521cef924533bfbc737ba4d0ec43e8923fa94b48de72de29f0cf；旧v9完整348条留f7f5d45。新残差反馈/四模式已实现，真实训练不变。90例数值最大绝对差1.3181e−7，主训练/梯度/RNG精确不变；完整共享41项、个人62项通过。

费用源2e3ed64，server93=3.5898ms/轮、local42=1.6212ms/选中人×倍率、额外64bytes/client真实上传。费用含cold慢点，未重测降费；90case准备90local/360步明确计数，原时序gzip工件和SHA保留。实际费用gate源272c701通过，三seed控制误差减少速率比1.0851/1.1884/1.3148；仍不是F1收益。首gate输出NumPy bool序列化失败已记日志并修复，无新训练/正式失败记录。

运行命令：uv run --locked --exact python agents/zzr/run_study.py agents/zzr/configs/round29.json。唯一源以manifest最后修改提交为准。顺序：canonical SCAFFOLD001–003、Uniform004–006、high007–009、low010–012、age013–015、random016–018。主high对canonical按原筛选门槛；四臂同费/同pool12，不能改挑控制。不编辑共享或top-level个人Python直到campaign退出。完成后跑protocol_bridge.py v10/v9、control_residual_mechanism.py、continuation_summary.py、analyze.py、audit_continuation.py、progress_report.py。

尚无稳定提高；211…226未用，旧确认/测试不访问，无push/merge/Champion。用户课程文档SHA不变且未stage。

以下为历史快照。

---

# 最新检查点：348条完成，控制残差方向通过两级诊断（2026-11-30）

尚无稳定Macro-F1提高，goal active。完整R28主结果−.001350904，12/12完成，累计348=342full+6partial。全记录审计通过；此前57项个人回归及新增2项pivotal数学专项通过。所有后续诊断没有新增正式F1记录，旧确认/测试无新增，211…226未用。只本地提交。

已拒绝：循环顺序、偏置预测方向、全阶段full-shadow、逐对平衡、soft-F1训练代理、模型位移刷新；各预登记gate与所有负结果在CONTINUATION.md。训练代理审计42旧模型/115416训练前向；控制误差分解3精确重放/2958完整client梯度推理/271056训练前向，无额外SGD探测。不能把重放或模型数当独立种子。

新方向两级gate通过：历史控制估计残差定位当前误差，三个相关.5468/.5118/.6498；实际刷新反事实源c8f2867，360次离线local/1440步，72实际更新逐字匹配，完整模型/轨迹/controls/RNG/F1精确重放。高残差刷新后误差相对uniform为.96156/.93708/.92675，平均下降约5.8%；不是F1提升。seed11第75轮负例保留。

下一步按CONTINUATION.md第29轮边界创建本地codex/zzr-control-residual分支/v10：只已选用户完整训练前向得到head梯度，再计算刚更新控制的平方残差、上传单标量，所有新增工作实测收费；原实际SGD/B/数据不变。主high、low/age/random同费控制共12full，加canonical6桥接，共18full；尚未实现/测费/正式运行。先数值与恢复/预算测试、完整回归、源码/费用/配置提交后才运行。v9完整348条留原分支。

用户docs/course-requirements.md SHA3039a07b36cb122086b34390641649c4e5d5fa72f6b01387e314af367dad402c，未stage；ghj372条/Champion/环境/原成本文件保持。最新表CONTINUATION_RESULTS.md；中期提纲MIDTERM_OUTLINE.md；原三轮RESULTS.md。

以下为历史快照。

---

# 最新检查点：第28轮结束（2026-11-30）

尚未稳定提高，目标active。codex/zzr-phased-forecast，v9协议不变。348/348个人开发记录complete（342full、6partial），全量审计通过；包含桥接和重复种子，不是348个独立重复。继承ghj372条不变，新增确认/测试0，211…226未用，无push/merge/Champion。

R28源e91e3c0，round28.json12full。主joint_without .900252901，canonical差−.001350904，2/3，117轮；joint_with .904246384、+.002642580、3/3；random_without .901211719、−.000392085、1/3；random_with .895990343、−.005613461、0/3。主未过筛选，有放回控制也不足原.003门槛，不扩大负候选、不改挑主。所有真实动态费用重建误差0、四臂同seed预热5轮完全匹配；无放回完整块每人一次且冻结预测误差抵消，主参与CV .019645，未转化为F1收益。

源码65403b1之后独占测量build355/reuse184单位，分别13.703/7.1024ms；local19和真实额外上传11112bytes/轮保持。57项个人回归通过（146.315s），共享v9原41项仍适用，check_repo --require-ready/sync --check通过。完整测量原时序保留，无重测降费。

下一步仅离线forecast_order_diagnosis.py：复用R26的12个已记录真实next-update状态，预测选12种无向五组环之一，均匀起点/方向，评价前缀误差。已在CONTINUATION.md登记严格gate；新训练/验证0。先提交诊断再运行；通过才实现、完整测费/比较，否则拒绝，不扫顺序权重或块长。诊断尚未执行。原用户课程文档SHA3039a07b36cb122086b34390641649c4e5d5fa72f6b01387e314af367dad402c，始终未stage。

复现：对应源提交执行 uv run --locked --exact python agents/zzr/run_study.py agents/zzr/configs/round28.json；旧ID跳过，新重训先prepare_replay.py生成新ID并提交。每条runs包含配置/种子/源/工件SHA。完整结果CONTINUATION_RESULTS.md，假设链CONTINUATION.md，中期8页提纲MIDTERM_OUTLINE.md。

以下为历史快照。

---

# 最新检查点：第27轮结束、第28轮实现中（2026-11-30）

尚未稳定提高Macro-F1，目标继续active。当前本地分支codex/zzr-phased-forecast，v9 hash411b7bb3ede8ffbe135ad3361efad530753f1c05fef20fed07273a4dac27381c。336/336个人开发记录complete（330full、6partial），含桥接与重复种子，不是336个独立重复；ghj全部372条继承记录不变。新增确认/测试0，211…226未用，无push/merge/Champion。

R27源59a6a82，round27.json，15/15完成：canonical .901603804；主phased-joint .896505644，配对差−.005098161，1/3正，125.667轮；phased-random .894808921，差−.006794883，0/3，122轮。固定B/2阶段策略未通过扩种子门槛，不扫描切换点。9条v8/v9模型/日志/曲线/controls/策略/RNG严格桥接；6条新策略真实动态账单逐轮重建误差0，两臂每seed前76轮完全一致。共享41项、个人55项回归已通过；全336记录审计通过。

R27前两条wall异常与Windows Modern Standby/恢复事件重叠，实际CPU仅10.421875/6.65625秒，证据r27-runtime-review.json；不支持CPU死锁，不能精确分解所有停顿。原始wall与工件未改。恢复后确认原进程已正常完成，未重复启动科学实验。

R28已登记但尚无性能结果：固定5=N/k轮复用预测分组，joint/random × 无放回/有放回共12full；主joint+无放回。验证跨轮预测偏差抵消与真实分组计算复用，明确区别于单纯参与均衡。每轮真实辅助预测、Tensor上传和local19保持；v9动态API分别完整测新build/reuse服务器工作，build下限355，不降低旧策略费用。共享代码/协议/原成本/B/真实SGD不改。原最强基线和扩种子/稳定门槛不变。

下一步：通过block_forecast专项后，先提交R27证据和R28实现/预登记，再独占测profile_block_forecast.py；冻结费用/四配置/round28.json并提交后才运行。当前无运行中的正式campaign。源码来源以manifest最后修改提交为准，旧ID不覆盖；实际重训先用reporting/prepare_replay.py登记新ID。用户docs/course-requirements.md仍未stage，SHA3039a07b36cb122086b34390641649c4e5d5fa72f6b01387e314af367dad402c。

以下为历史交接快照。

---

# 第26轮结束（2026-11-29）

**尚未稳定提高Macro-F1，goal仍active。** 当前分支codex/zzr-paid-head-forecast，v8 hash bc772e7701b64d4d563247b81dae24db8cc23772808f74999c37411f3622b605。321/321开发记录complete（315full、6partial），正式失败0/未完成0；包含桥接/重复种子，不是321个独立重复。ghj372条（含175正式矩阵）完整继承，个人新增不混计。只训练/开放验证，新增确认/测试0，211…226未用；仅本地提交，无push/merge/Champion。

## 本轮源码与结论

- R25源3369be8，round25.json，15full。已付费预测下次4×16 minibatch的四步输出头变化，主训练/RNG不变；server233单位8.9938ms，local19单位.7334ms×每选中设备倍率，真实新增上行11112bytes/轮，预热同费。主antithetic .899647216，对canonical .901603804差−.001956589、1/3正；random_pairs .898741463；recursive .897161131。主109.333轮对canonical144.333，未扩种子。6个v7/v8模型/轨迹/字节/预算桥接精确。
- R26源38e7495，round26.json，12full。5个六人组联合优化预测方差×参考轮时，均匀取一组，每人条件概率1/5；60个真实cache/tie组合的Gram优化与原full-vector分组完全一致。新完整server费355单位13.703ms（不低于233），local19和真实字节不变；优化目标保留R25参考截距，但实际账单按355。
- 主joint .900762374、canonical差−.000841430、1/3正、110.667轮，未过扩种子门槛。variance_only .902608866、+.001005062、2/3；speed_only .903706441、+.002102637、1/3；random .896184208、−.005419596、1/3。不能把消融改成预注册主候选，也不能用其较弱分数替代canonical。
- 9个R25和12个R26候选所有轮的真实费用重建误差0。R26主预测方差约.001354对random .009100，最大设备倍率平均12.248对variance_only15.437；50次交换上限从未触发。机制存在但F1仍未稳定提高。

## 诊断与失败均保留

静态class_mean288、单次forward预测、速度档内预测配对都未通过预先门槛；不继续这些参数网格。四步head预测通过，但全程部署的实际F1为负。v8昂贵原型447/34单位保留，Tensor/NumPy优化后233/19，90例数值等价检查通过，真实主训练精确不变。

forecast_phase_diagnosis.py（b900fc5）复用旧观测：早期6–50 MSE/zero=.605/.560/.704，均已<.8，拒绝“早期预测不准所以延迟”的解释。forecast_trajectory_diagnosis.py首尝试9a9819d误用共享默认8轮，被日志桥接assert拦截；仅8轮诊断前缀、探测0、正式记录0，失败记在CONTINUATION.md。

修正源1d48470显式max_rounds=None：3条R26主轨迹精确重放，固定25/50/75/100轮共360次离线local/1440步，72个实际选中更新逐字匹配；12点真实full方差比.381–.736、实际variance×time比.482–.933，全部优于同状态均匀基线。原模型/日志/曲线/末F1/私有RNG精确，原工件SHA不变。三条重放重复既有开放评价，不能算新独立性能证据。原始artifacts/zzr-diagnostics/forecast-trajectory-v1.npz及SHA在对应evidence。

## 下一步：阶段化计算，尚未实现

固定前B/2低开销uniform，之后5个六人覆盖组收集真实付费预测，再用原joint；机制是早期推进真实训练与后期抑制噪声之间的计算分配，不是早期预测精度失效。当前观察的均匀噪声/人口平均更新模方第25轮.807/1.338/.895，第100轮5.550/3.361/2.485，仅探索性支持；尚无阶段策略F1结果。不扫阶段位置。

这需要新本地v9分支/协议：当前v8全321条保留；逐轮动态请求决定是否真实执行辅助预测、上传metadata、本地费用，早期真正不执行才不计相应费。完整测新cheap/paid服务器工作，原费用系数/local19不降低。严格测试动态切换、预热、真实bytes、预算拒绝全状态回滚、恢复。legacy默认保持。最小15full：SCAFFOLD/Uniform各3与旧R26 always-joint3共9桥接，phased-joint/phased-random各3。详细实现边界在CONTINUATION.md末尾。

## 检查与恢复

- 321条全量审计通过；v8共享41项先前通过，最新个人51项通过（96.639s），check_repo --require-ready与sync --check通过。无需无故重复已通过测试；共享修改后须重跑。无新增Ubuntu CI。
- 原数据、实际模型/SGD/LR/聚合/B=9.836224400345905/原成本/环境/ghj/Champion不变。原AMD参考与Intel附加成本测量限制继续披露。R26测量启动与等价检查退出可能短暂重叠，原时序保留，没有重测降费。未知内存null。
- 用户docs/course-requirements.md保持未stage，SHA3039a07b36cb122086b34390641649c4e5d5fa72f6b01387e314af367dad402c，备份artifacts/zzr-three-rounds/course-requirements.preserved.md。
- 复现必须先切对应源提交：uv run --locked --exact python agents/zzr/run_study.py agents/zzr/configs/round26.json。原ID跳过；实际重训用reporting/prepare_replay.py新ID并先提交。所有runs不可变，大工件在本地artifacts并校验SHA。
- 完整表CONTINUATION_RESULTS.md；全部假设链CONTINUATION.md；八页中期提纲MIDTERM_OUTLINE.md；原三轮RESULTS.md。远端main/PR1/旧Windows+Ubuntu CI仅开工时已核验快照，未宣称新远端状态。

以下为历史交接快照。

---

# 最新检查点：第25轮结束（2026-11-29）

尚未稳定提高Macro-F1，目标继续active。当前分支codex/zzr-paid-head-forecast、v8，hash bc772e7701b64d4d563247b81dae24db8cc23772808f74999c37411f3622b605。累计309条开发终态，303full+6partial，全部complete；包含重复桥接，不能称309个独立重复。旧v7完整状态保留于4a85523。继承ghj372条/175正式矩阵不变。

R25源3369be8，round25.json，15full：已付费下次4×16 minibatch的四步输出头预测，主训练/RNG不变；233server单位+19每客户端一次单位×速度，新增Tensor上行11112bytes/轮，预热同费。主互补配对 .899647216、相对canonical−.001956589、1/3正、109.333轮；同费随机配对 .898741463、递归 .897161131；canonical .901603804、144.333轮。未过扩种子门槛，不保留原主候选。6baseline精确桥接，9候选逐轮费用重建误差0。

静态class_mean288诊断未过预登记门槛；单次forward预测失败。辅助四步head预测MSE/zero=.597/.622/.676通过，因此才实现v8，实际F1仍为负。昂贵全模型shadow仅诊断、未免费部署。v8原型447/34单位测量保留，实际Tensor/NumPy优化后233/19；90个真实状态数值对照通过，最大绝对误差2.98e−7，真实主训练逐字不变。共享41项、个人49项通过，新增Ubuntu CI未跑。

下一步已登记forecast_tier_diagnosis.py：仅三个R25主候选末状态，90次离线下一步local调用比较全局/档内互补配对的真实full更新条件方差×期望费用。先诊断，未正式实现/未有性能证据。全部原停止方向/负结果见CONTINUATION.md，不降低门槛、不扫参数。211…226仍未用，只训练/开放验证，旧确认/测试无新访问。

用户课程文档SHA3039a07b36cb122086b34390641649c4e5d5fa72f6b01387e314af367dad402c，保持未stage。仅本地提交，无push/merge/Champion。复现先切对应源，再用锁定uv命令运行manifest；旧ID跳过，新重训用prepare_replay.py新ID并先提交。下面为历史交接快照。

---

# 最新自主研究交接（2026-11-29，第24轮结束）

目标仍active，**尚未稳定提高Macro-F1**。不降阈值、不把代理改善或个别种子正差称成功。只本地提交，不push/merge/Champion；训练与开放验证以外无新访问。稳定规则保持CONTINUATION.md开头：冻结候选后两批8新开发种子，两批正、合计均差≥.005、至少12/16正且配对95%区间下界>0。211…226仍未用。

## 当前可恢复状态

- 分支codex/zzr-paid-gradient-moments。294/294开发终态complete（288full、6partial）；正式失败0，新增确认/测试0，含重复桥接及已用种子，不是294个独立重复。ghj原372条/175正式矩阵完整继承，不算个人新增。
- 当前v7 hapt-v7-zzr-paid-gradient-moments，hash e7880564d35f448398d28d02042a73b8dca89fe73abb09291fcd13ef1f9ba388。本次R23/R24仅个人工作区代码；数据、模型、SGD、聚合、LR、B=9.836224400345905、原成本文件都未更改。v4/v5/v6历史分支及全部记录保留。
- R23源567e0b5，9full，configs/round23.json：1随机anchor+12池内余下最低/最高/随机5人。low .895327075，primary−.006276729、0/3；high .901372233、−.000231571、1/3；random .897784191、−.003819613、0/3。25单位=.965ms，全流程及预热同费。停止size/anchor/池大小搜索。
- R24源30751be，9full，configs/round24.json：过去6D控制互补配对，15对均匀取3对，每人条件概率1/5。antithetic .896205145、primary−.005398659、0/3；random_pairs .900771547、−.000832257、1/3；同费recursive .898665917、−.002937887、1/3。59单位=2.2774ms，预热同费；未达到扩种子门槛。
- R20–22的梯度一致性/速度档/曝光均衡均未提高F1；原三轮和历史高RMS小信号都未通过扩展种子复验。逐轮完整结果在CONTINUATION_RESULTS.md，全部推理和停止规则在CONTINUATION.md，不重新打开已停止的偏好强度、复选周期或分组大小网格。

## 本次机制与诊断结论

1. 训练类别曝光：样本量与改善类别曝光方向Spearman−.454；low真实曝光L1=.064–.067，对random约.079–.081，但F1下降。等类曝光不是Macro-F1的等价目标。训练标签统计仅离线诊断，策略只读合法train_examples。
2. R24冻结历史cache的配对均值误差方差仅uniform的13%–16%、recursive的33%–40%；455组合穷举边际概率和方差公式通过。真实9条cache等于server最新control、全轮收费和6人唯一性通过。代理确实降低，性能未提高。
3. 控制刷新诊断源c419383：时间/头位移缩放均不如原last-change，拒绝实施。创新预测源fbbbb90：固定−.5last_delta的MSE/zero=.958/.936/1.010，未达到三种子均至少5%降低，拒绝实施/调系数。SCAFFOLD option II的校正更新差异取决于本次Δc_i，不能把旧c_i异质性当成校正后真实更新。
4. 既有R6错误审计汇总（open_error_summary.py）与v7逐用户分数精确桥接，训练难度仍不能可靠预测开放难度。一次新脚本撞已有文件被guard拒绝；旧源码恢复、原证据未改，改为复用现有150行观测，不新增独立重复。
5. 源356244e的update_variance_budget.py固定三个canonical末模型，2优化器×30用户×8私有重复，1440次离线local调用/5760SGD步，wall5.739773s/CPU5.453125s。三个checkpoint SHA不变，不生成新完整B模型、不评验证。全3526维组间方差占比SCAFFOLD39.80%/25.49%/24.37%，同模型FedAvg71.62%/72.32%/70.08%。仅固定一轮条件方差，不是准确率上界。
6. 源c6c874c分开draw0历史头更新与另外7次评估：FedAvg配对总方差/uniform=.613/.708/.615，但对recursive=.828/.986/.856，第22种子未过预登记.95门槛，未据此新增FedAvg性能候选。保留所有正负诊断，不挑其中通过的种子。

原始离线样本artifacts/zzr-diagnostics/update-variance-v1.npz，SHA984c46a181ced1658a89062c2c0afc38e14f39fde24c1a9f2718657de473b673；原始control-refresh-v1.json和各compact证据SHA都保留。这些额外探测不能当免费在线信息，诊断随机流不算新的开发训练种子。

## 下一步：仅待诊断，未实现/未正式登记

动态梯度代理受噪声和时间差影响。可先检查训练数据的静态类别特征均值（6类×48维）是否提供更稳定的用户代表性：离线只读训练，固定相似分层，与已保存的1440局部更新样本对照；不按开放用户ID分组、不使用验证标签构造表示，不扫描特征组合。先预登记判据再计算，检查真实full3526更新方差而不只看表示距离。

这不是已验证方向。只有可行性证据足够，才考虑把这些统计变为线上输入；当前政策接口不允许免费读取训练特征/标签。若实施，必须另版本化一次性客户端统计计算、真实上传字节、预热收费，并重跑受影响canonical。不要为凑正结果调整训练规则或原预算。若诊断不支持，应拒绝并记录，不强行加复杂策略。

## 检查、复现和用户文件

- v7共享41项回归先前通过；最新个人45项通过（含R23/R24全状态恢复与预算回滚），日志artifacts/zzr-three-rounds/continuation-workspace-tests-r24.txt。check_repo --require-ready、sync --check通过。294条完整审计通过，无未完成正式运行。
- 审计发现R23/R24配置在Windows写为CRLF、Git规范为LF；18条record哈希逐字节匹配CRLF源码，工件method也与提交JSON相同。原记录/配置/结果不重写；audit_continuation.py只接受Git原字节或其确定的CRLF变体，并增加工件配置语义核对。原因和全部18条证据见evidence/config-line-ending-audit.json。以后写配置显式newline='\n'。
- uv0.12.23/CPython3.11.17/既有.venv/锁不变。峰值内存未知null。新增费用实测Intel与原AMD参考硬件不同，保守原Oort单位计费，未重新校准原成本；不声称跨硬件真实时延保证。R23测量与专项测试短暂并行可能保守抬高wall费用，已如实记录。
- 对应源提交下：uv run --locked --exact python agents/zzr/run_study.py agents/zzr/configs/round24.json（R23类同）。原ID跳过；新重训用reporting/prepare_replay.py新ID并先提交。当前后续源码不能直接运行旧manifest冒称旧源。
- 工件artifacts/zzr-r*/artifacts.zip、runs/不可变摘要、CONTINUATION_RESULTS.md全表、MIDTERM_OUTLINE.md八页提纲保持齐全。汇总和审计脚本在reporting/。
- 用户docs/course-requirements.md未stage、字节完整，SHA3039a07b36cb122086b34390641649c4e5d5fa72f6b01387e314af367dad402c；备份artifacts/zzr-three-rounds/course-requirements.preserved.md。所有ghj历史与Champion不变。
- 远端main/草稿PR1/Windows与Ubuntu CI仍仅开工时核验快照；未push，本次新增代码只有本地Windows验证，无新Ubuntu CI。目标active，不能标complete或因负结果标blocked。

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
