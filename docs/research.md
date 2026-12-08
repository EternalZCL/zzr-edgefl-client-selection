# 研究判断与相关工作 (`docs/research.md`)

本文件记录当前研究判断与各赛道探索方向。以下方向均为**可随新证据更新的研究建议**，而非强制限制。

## 1. 问题定位与场景映射

核心问题：在**强数据异构（Dirichlet α=0.1）**、**终端算力异构（1x / 2.5x / 6x）**及**端边快 / 边云慢两级带宽约束**下，如何在固定模拟时间预算内最大化全局感知质量（Macro-F1）与尾部客户端公平性，同时压缩广域网通信开销。

在最终课程报告中，该抽象可直接对应智慧工厂多车间设备视觉/传感监测或城市交通多路口协同感知场景（24 终端 ↔ 4 边缘网关/RSU ↔ 1 中心云）。

## 2. 各赛道当前判断与高潜力方向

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

## 3. 当前开发迭代：覆盖与动量（zzr，2026-12-08）

继承 `fce08d9` 的共享底座和融合方法，旧 HAPT 结果不参与本轮比较。只看 `val`，不读取测试成绩。`combined` 是本轮需要超越的开发最强方法；`fedavg` 保留为简单基线。

- **假设 H1（覆盖）**：每边缘 6 人中独立抽 2 人、重复 3 轮，平均只覆盖 `6 * (1 - (2/3)^3) = 4.22` 人。固定每 3 轮随机遍历全部 6 人，可能降低局部更新的抽样波动，提高同预算终点 Macro-F1。若覆盖增加但配对成绩不提高，则不支持该方向；其随机数路径不同，因此比较配对种子而不声称客户端序列完全相同。
- **假设 H2（动量）**：融合方法的更新方向与历史速度相反时，动量可能产生过冲。关闭动量是最小诊断；记录已聚合更新和已有速度的余弦，无额外数据或上传消息，不将曲线最高点当作终点成绩。
- **第 1 轮**：主条件 `alpha=0.1, B=180s, seeds=1,2`，比较 `combined`、`combined_cycle`、`combined_no_momentum` 与 `fedavg`。保持模型、数据、步数、学习率、压缩和记账器不变。
- **第 2 轮**：根据配对结果选一个机制方向，做单项实现/必要组合消融，不开展参数网格搜索。
- **第 3 轮**：若有值得保留的候选，固定实现，在新增开发种子 `3,4,5,6` 上复验，并以 `alpha=0.3 / 1.0` 检查适用边界。这些仍是开发验证，不能冒充独立最终测试；`101,102,103` 继续保留。

正式运行先提交代码，`scripts/dev_study.py` 保存提交号、配置、种子、命令、环境、完整曲线及失败。数值和结论原位更新到 `docs/evaluation.md`，大日志保存在忽略目录 `results/`。

第 1 轮未支持周期覆盖或删除动量，详见评测文档。第 2 轮检验**上传保真度假设**：稀疏残差的延迟释放可能与动量共同放大更新波动，完整低比特上传可能更合适。新增 `combined_dense8` 和 `combined_dense8_no_momentum`，与已跑的 Top-K 有/无动量构成 2×2 对照，仍使用种子 1、2、alpha=0.1、180s；若完整量化不提高同预算终点分数，则不支持这个候选。该实验改变的是编码算法及其真实消息大小，没有修改共享成本公式。

周期参与和服务端动量调度已有相关工作。本轮是对本仓库具体组合的机制检验，不宣称发明这些原则；相关研究也不替代本机对照实验。

**延伸方向：固定末段参数平均。** 完整 int8 在新增种子 3、4、5 均下降；原方法和候选的后段曲线仍大幅振荡。下一次最小实验保持原 combined 的训练、抽样、压缩、动量及通信完全不变，只对 135 秒（总预算的 75%）后已经收到的云模型做参数算术平均，作为输出模型。阈值预先固定，不扫描窗口，不选验证集最高分，不平均验证预测/分数；平均模型不反馈给客户端训练。假设：终点单次模型的噪声是主要损失之一，平滑已得到的参数可提高终点质量，而无需更多 SGD 或上传。

先在开发种子 1、2 做最小验证；若有效，将种子 `7,8,9,10` 预先登记为新的开发复验种子（与本轮已用的 1–6 分开），固定实现后配对原 combined。逐同步核对训练更新范数/余弦、计算步数、轮数和通信与原方法完全相同，以排除改变训练轨迹。所有结果仍属 val 开发，不能替代 test 最终验收。

末段平均在新增种子 7–10 上 3/4 胜但平均仅 +0.006940，尚不能认为稳定优于原方法。继续检验**云端步幅退火**：前 90 秒保持云端步幅为 1，随后按剩余模拟预算线性减至 0，动量仍为 0.7；本地 SGD 学习率、步数、选择和计费不变。与只平均输出相比，这一机制直接减小后段训练模型的更新幅度；阶段界点固定为一半预算，不做参数搜索。

先跑种子 1、2；若有依据保留，预先登记 `11,12,13,14` 为新开发复验种子，同场景配对原 combined、末段平均和云端步幅退火。最强比较对象包含本轮已观察到有平均收益的末段平均，不能只与原方法比较。独立 test 与保留种子仍不使用。

单独云端步幅退火在两个筛选种子均低于末段平均，因此不执行其 11–14 复验。账单显示原方法约 71% 时间用于同步客户端计算，快设备与慢设备在相同步数下耗时差 6 倍。下一方向改为**计算时间匹配 + 更新归一化**：以中档设备做 10 步的时间为目标，快/中/慢设备做 25/10/4 步；每个客户端上传更新在边缘按 `10 / 实际步数` 缩放，保留样本量加权。它是固定参考步数的归一化，不宣称完整复现 FedNova。

先比较 `combined_matched_time`、`combined_matched_decay`、`combined_short_decay`，种子仍为 1、2。前两者检验增加有效训练机会是否让后段退火更有用；`short` 让所有客户端做 4 步并同样归一化，区分收益来自拉齐设备计算，还是只是缩短同步周期。允许真实 SGD 数量增加，但每台设备的实际步数必须按原速度档位计费，不能修改计算成本。尚未运行的 11–14 仍保留给固定候选后与最强开发对照的配对复验，不能把未跑的条件写成已完成。

筛选中最简单的 `combined_short_decay`（统一 4 步、10/4 补偿、后半程云步幅退火）在种子 1、2 均优于末段平均和异构步数匹配，且总 SGD 更少，优先保留。先做两项必要消融：`combined_short` 去掉后半程退火；`combined_short_unnormalized` 保留 4 步和退火但取消 10/4 补偿。然后在尚未使用的 11–14 上固定候选，与末段平均及较强的消融方法配对；不调整 4 步、参考 10 步或退火窗口。

固定候选后的敏感性方案：`alpha=0.3 / 1.0`，开发种子仍为 1、2，180s；同场景重跑 FedAvg、末段平均、无退火短步数和完整短步数候选。它只改变协议允许的客户端异构场景，不改变训练池、平衡验证集、模型或成本公式。所有场景完整保留，不能用较有利的 alpha 替代 alpha=0.1 主条件，也不据此再调候选参数。

11–14 复验对末段平均 4/4 胜，但对更强的无退火短步数仅 3/4 胜，seed 14 回退 0.037913。为估计该回退下的平均收益和波动，一次性追加开发种子 `15,16,17,18`，仅配对无退火短步数与完整候选，全部跑完后再汇总。实现继续冻结，不调整退火窗口，不因中途出现正/负结果挑选或替换种子；新增 11–18 单独汇总，筛选种子 1、2 另列。

## 4. 核心参考文献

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
