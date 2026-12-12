# 研究判断与相关工作 (`docs/research.md`)

本文件记录当前研究判断与各赛道探索方向。以下方向均为**可随新证据更新的研究建议**，而非强制限制。

## 1. 问题定位与场景映射

核心问题：在**强数据异构（Dirichlet α=0.1）**、**终端算力异构（1x / 2.5x / 6x）**及**端边快 / 边云慢两级带宽约束**下，如何在固定模拟时间预算内最大化全局感知质量（Macro-F1）与尾部客户端公平性，同时压缩广域网通信开销。

在最终课程报告中，该抽象可直接对应智慧工厂多车间设备视觉/传感监测或城市交通多路口协同感知场景（24 终端 ↔ 4 边缘网关/RSU ↔ 1 中心云）。

## 2. 同学重构时的起步方向（继承内容）

本节保留重构底座的出发点，并非本轮新增实验证明；当前取舍以第 3 节和评测文档为准。

- **Track A（`tracks/track_a_hierfl.py`：云-边-端分层聚合与调度）**
  - 探路中单靠固定 3 轮边缘预聚合已带来 `+0.1205` Macro-F1 与 `-54.7%` WAN 流量。
  - 值得探索：
    - 缓解同步木桶效应：对 6x 慢终端动态减少本地步数并配合归一化聚合（如 FedNova 思想），或采用时延/陈旧度感知的边缘内客户端采样。
    - 边缘聚合周期 $\kappa_1$ 的动态调度（前期快同步稳方向，中后期提高边缘局域网利用率）。
- **Track B（`tracks/track_b_compression.py`：通信压缩与误差反馈）**
  - 探路中 2 层云-端直接做 Top-10% FP16 稀疏化将总轮数从 43 提至 74.5，但每轮下行仍占全量 32-bit 带宽，且强 Non-IID 下高稀疏易加剧方差。
  - 值得探索：
    - **8-bit 随机量化（QSGD）**或 **Top-K + 8-bit 混合压缩**，以及探索下行压缩/分阶段压缩率。
    - 分层差异化压缩（保留偏置项和分类头更高精度，仅高比例压缩卷积/全连接主权重）。
- **Track C（`tracks/track_c_antidrift.py`：强 Non-IID 抗漂移与服务端聚合）**
  - 探路中零额外通信的 `FedAvgM + FedProx` 已带来 `+0.0449` 提升，而传统 `SCAFFOLD` 因双倍 WAN 通信在紧时间预算下吃亏。
  - 值得探索：
    - 服务端自适应优化（`FedAdam` / `FedYogi`）、更新范数裁剪与学习率余弦退火。
    - 零额外通信的局部抗漂移机制（如 `FedDyn` 动态正则、本地 logit 调整 / 分类头校准、特征对齐或动量校正）。
- **Combined（`tracks/combined.py`：协同融合与消融）**
  - 起步融合版已达 `0.7370`，但种子波动较大（`±0.0460`）。后续重点是将三条赛道各自验证有效的稳定机制整合进来，做清晰递进消融（`FedAvg → +A → +B → +C`），并补充 `alpha=0.3 / 1.0` 敏感性验证。

## 3. 当前研究判断（zzr，2026-12-08）

继承 `fce08d9` 的数据、模型、账本、基线和融合实现，本轮只新增 `tracks/` 机制、研究入口及配对汇总。旧 HAPT 数字不参与 Fashion-MNIST 比较。正式运行前提交代码；完整配置、种子、提交号、命令、曲线和失败记录保存在本地 `results/zzr_stability*.jsonl`。每轮假设、变化、结果及下一轮依据统一见 [evaluation.md](evaluation.md)，登记过程可由 Git 追溯。

### 保留的候选与机制

当前保留 `combined_short_decay`：各客户端每次本地训练 4 步，将上传增量乘以 `10/4`，仍每 3 次边缘同步汇总到云；前半程云步幅为 1，后半程按剩余模拟预算线性降低，动量保留 0.7。原 combined 默认行为未替换，参数从提交 `4e8b863` 起冻结。

可用人话解释为：**每个人少单独练一会儿，让大家更早交换结果；训练后半程再缩小全局改动，避免最后几次大幅更新把已有模型带偏。** 短步数的更新补偿避免仅因每次训练变短而把有效更新幅度一起压低。它不是完整 FedNova 复现，也不宣称短训练或退火原则原创。

主条件 8 个新增开发种子的配对结果支持平均收益；最强短步数对照与候选的 SGD、通信和模拟时间账单完全一致。短步数相对原 combined 则增加通信频率：只能说在固定时间内重新分配计算与通信，不能说免费提分或 WAN 同时下降。消融支持补偿和后段退火有用，但补偿消融仅有筛选种子，尚未证明唯一因果机制。

### 重要负结果与边界

- 覆盖全部客户端没有稳定提高 Macro-F1；删除动量两个筛选种子都退步。方向冲突不等于动量无用。
- 完整 int8 在筛选种子均值略有提升，新增种子复验失败，放弃作为当前主候选；编码仍可复用。
- 末段参数平均的扩种收益较弱，保留为强对照；单独云步幅退火未超越它。
- 快/中/慢设备做 25/10/4 步使总 SGD 增加，却不如统一 4 步。计算吞吐增加不保证模型质量增加。
- 最终候选仍有 seed 14 回退。结论限于当前开发集、模型与成本条件；扩种是看到开发结果后登记，描述性区间不能作为事先固定样本量的独立显著性检验。

### 下一阶段建议（未执行）

先保持候选冻结，不继续用同一验证集搜窗口或步数。独立验收需另行登记具体代码提交、数据使用历史、方法、种子、指标和判定方式。可比较 FedAvg、原 combined、末段平均、无退火短步数和完整候选，在主条件下配对保留种子 101–103；主指标为预算终点 Macro-F1，同时报告每种子差值、WAN/Total 字节、SGD 及尾部代理指标。先核实团队未用 Fashion-MNIST test 做选择，才可将其作为独立最终测试；若已用过，另定未污染评估方案并重跑对应对照，不能靠更换种子恢复数据独立性。测试后不按测试成绩反复改参数。

更换带宽、模型或任务的外推尚未验证；这些可成为后续研究，不是本轮已经获得的结论。

### 12 月 12 日继续开发的登记

基于已发布的 zzr 分支 `f2d743d`。团队在 `origin/codex/ghj-gemini-stability` 的 `3d0e10d` 已记录使用官方 test 与 101–103、201–205，后续不能将同一测试集视作全新独立数据。本轮全部运行只评分开放 val，排除以上两组种子，保留上轮 `combined_short_decay` 的参数和默认实现。主条件仍是 α=0.1、180 秒、预算终点全局 Macro-F1。

**第 1 轮假设**。每边缘每个云周期有 6 个参与名额，旧候选分三批各随机抽 2 人，可能重复。若参与覆盖是主要瓶颈，三批随机遍历 6 人的 `short_cycle` 应超过原法。若边缘内连续更新与等待更重要，同一云模型下 6 人同时训练再一次加权的 `short_parallel` 应优于两种分批方案。继续使用 4 步、10/4 补偿、Top-K 与后半程退火。并发人数改变属于调度变量，账本按 6 人全部字节及最慢计算时间收费，多完成的 SGD 与通信均需披露。

以种子 1、2 筛选，复用同环境同配置的既有强对照及 FedAvg。若有方向领先，再用保持同一云起点的分批对照区分聚合和并行吞吐的贡献。后续复验前冻结实现、种子和比较方法，不能把筛选结果混入新种子。不同分支只借鉴机制，不用同学的测试成绩选择方案。

**第 2 轮假设**。无放回遍历初筛领先，全员并行虽完成更多训练却未领先。运行 `short_deferred`，种子仍为 1、2。它与 `short_cycle` 使用相同参与顺序、计费、每客户端小批次和云步幅，三批均在周期初模型上训练，最后一次性按样本量加权。如果质量下降，不能将统一起点视为主要改进。同时用它与并行方案核对开始退火前的同步轨迹，观察额外吞吐的效果。

## 4. 中期汇报提纲

课程通知仍要求 HAPT 数据准备与 48 维特征；应先交代已完成的旧任务，再说明新框架的研究推进。以下 HAPT 描述已核对 `legacy-hapt-v10` 中的 [数据源码](https://github.com/EternalZCL/zzr-edgefl-client-selection/blob/2148442/benchmark/data.py)、[配置](https://github.com/EternalZCL/zzr-edgefl-client-selection/blob/2148442/configs/benchmark/hapt_v1.json)及模型实现，不表示本轮重跑过 HAPT。

1. **问题与分工**：有限时间内，终端数据和速度不同，怎样协同训练得更好。区分团队已有数据/基线、同学重构的云边端底座、本轮新增算法与实跑；不要把框架重构算成个人算法提升。
2. **HAPT 筛选、清洗和整理**：30 名用户对应 30 个客户端；读取三轴加速度和三轴陀螺仪，仅保留 6 类基本活动，排除过渡动作。校验下载校验和、传感器维度/长度、有限数值和标签边界，异常直接报错；活动段两端各避开一个样本，按 128 点窗口、128 点步长切分并审计无原始样本重叠。实现没有额外滤波或插值，不能在汇报中虚构这些步骤。
3. **48 维具体怎么来**：6 个通道各计算 8 项统计量，按通道依次拼接成 `6×8=48`。对窗口序列 `x[1..128]`，分别是均值、总体标准差（分母 128）、最小值、最大值、中位数、四分位距 `Q75−Q25`、相邻差绝对值均值 `sum(abs(x[t+1]−x[t]))/127`、均方根 `sqrt(mean(x²))`。全体训练窗口拟合每维均值/标准差后用于全部划分；极小标准差替换为 1，不拿验证或测试拟合归一化。
4. **旧数据如何训练**：每位用户第一条记录用于训练；之后每个活动的首段用于验证，其余活动段用于测试，按完整记录/活动段分割。固定 `48→64→6` 的 ReLU MLP，每轮选 6 个客户端，每人本地 SGD 4 步、batch 16、学习率 0.1，客户端等权聚合；20 人开放验证、10 人确认验证。旧确认/测试已用于此前研究，不能当新的独立验收。原始训练规则与预算以历史版本为准。
5. **新框架与本轮结果**：Fashion-MNIST 平衡训练池 12,000 张、开放验证 5,000 张，24 终端—4 边缘—1 云、固定 SmallCNN；图像直接进入 CNN，不使用 HAPT 的 48 维特征。主指标已改为全局 10 类 Macro-F1，不能与旧版客户端等权 6 类 Macro-F1 拼成一条增长曲线。按“诊断负例→简单候选→新种子配对与消融”讲证据，数字直接使用评测文档。
6. **下一步**：展示当前候选的固定复现命令和负例，说明独立验收尚未执行；先登记独立评估，再检验保留数据上的效果与通信代价。真实工厂/交通设备部署、HAPT 上复现新候选均未完成，作为设想列出。

## 5. 核心参考文献

1. McMahan et al., *Communication-Efficient Learning of Deep Networks from Decentralized Data* (FedAvg), AISTATS 2017.
2. Li et al., *Federated Optimization in Heterogeneous Networks* (FedProx), MLSys 2020.
3. Karimireddy et al., *SCAFFOLD: Stochastic Controlled Averaging for Federated Learning*, ICML 2020.
4. Liu et al., *Client-Edge-Cloud Hierarchical Federated Learning* (HierFAVG), ICC 2020.
5. Stich et al., *Sparsified SGD with Memory* (Error Feedback), NeurIPS 2018.
6. Reddi et al., *Adaptive Federated Optimization* (FedAdam / FedYogi), ICLR 2021.
7. Wang et al., [Tackling the Objective Inconsistency Problem in Heterogeneous Federated Optimization](https://arxiv.org/abs/2007.07481) (FedNova), NeurIPS 2020.
8. Acar et al., *Federated Learning Based on Dynamic Regularization* (FedDyn), ICLR 2021.
9. Sun et al., [On the Role of Server Momentum in Federated Learning](https://arxiv.org/abs/2312.12670), AAAI 2024：分析服务端动量及阶段式超参数调度。
10. Crawshaw and Liu, [Federated Learning under Periodic Client Participation and Heterogeneous Data](https://papers.nips.cc/paper/2024/file/0f98645119923217a245735c2c4d23f4-Paper-Conference.pdf), NeurIPS 2024：研究周期参与与异构数据；本文的简单遍历采样并非其 Amplified SCAFFOLD 算法。
11. Izmailov et al., [Averaging Weights Leads to Wider Optima and Better Generalization](https://arxiv.org/abs/1803.05407), UAI 2018：权重轨迹平均的相关研究。本轮仅采用末段参数平均原则，不宣称复现其全部 SWA 实验或提出新的平均算法。
