# 研究问题和实验选择

## 任务

以多站点服饰图像分类为仿真场景。每个站点有若干采集终端，站点之间的商品类别占比和设备计算速度不同。每台终端保留自己的训练图像，站点网关先在局域网聚合，再通过共享回传链路与云端交换模型。用 Fashion-MNIST 模拟类别偏斜，未采集真实站点的带宽、时延或设备分布。模型更新仍可能泄露信息，本实验不提供形式化隐私保证。

研究问题是共享回传带宽受限、终端速度和数据分布不同时，怎样在固定时间内提高分类质量，代价是多少。主指标为终点 Macro-F1，同时报告准确率、WAN 与总流量。最弱客户端的代理表现和首次达到目标得分的时间用于解释差异。集中式训练提供集中数据下的参考水平，不能当成同一时间预算下的上界。

## 为什么选择这些组合

团队整合保留两条有独立动机的研究线。第一条用端边低精度传输、同步周期和固定尾段平均权衡带宽与输出稳定性。第二条通过短步数、INT8 传输和速度配对争取更多同步，再在云端重新分配层内的更新幅度。详细规则见[设计文档](design.md)，结果和负例见[评测文档](evaluation.md)。

| 问题 | 固定的条件 | 只改变什么 |
| --- | --- | --- |
| 云端方向拉齐和尾段平均是否互补 | INT8、三批一同步、速度配对、短步数与时间退火 | 两项各开关一次，形成四格对照 |
| 减少流量的主要来源是什么 | FP16 云下行、固定后半程平均、每端 10 步、普通随机抽样 | 先只把端边 FP32 换为 FP16，再只把同步间隔从三批缩为两批 |
| 方向变换能否迁移 | 两批一同步的 FP16 方案，保持原排班和平均规则 | 只加方向拉齐 |

尾段平均只影响评价模型，可以抑制末段波动，也可能保留了过早的模型。时间退火本身已缩小后期步幅，二者能否叠加需要实验判断。对每个种子先求“已有方向拉齐时加平均的变化”，再减去“未拉齐时加平均的变化”。这一交互差值描述平均的边际收益如何改变，不能单独说明组合超过了最好的单项。

同步间隔缩短会改变云端更新次数、每次聚合的参与人数和流量。把它与端边位宽同时改变，会混淆节流来源。速度配对要求三批正好覆盖六台终端，直接换为两批又会改变覆盖规则，因此在两批条件下保留普通随机抽样，仅迁移云端变换。观察到两批方案的 WAN 增幅后，额外在三批方案上应用同一变换，检验在较低 WAN 下能否保留收益。这是针对现象追加的对照。

旧开发中，单独按正余弦抑制动量没有带来明确收益，进一步压缩等待时间也不一定提高准确率。这轮保留相应代码入口，集中算力检验两个有正面证据的云端机制。这里的优先级只针对当前实验，不限制后续研究。

## 当前取舍

- **以分类质量为主**，保留 `aligned_polar` 作为下一阶段候选，保留 `compact_aligned` 做同账本对照。固定后半程平均在这条训练路径上持续回退，先不叠加。可检验后半程仍有进步、平均包含了过早模型这一解释，但现有实验不能确认原因。
- **通信取舍**。固定时间内 `lan16_polar_tailavg` 的 WAN 流量较低。固定流量时，两个方案的排序随上限变化，见[验证曲线分析](evaluation.md#fp16-端边传输与同步周期)。FP16 路径上尚未单独验证平均的净收益。
- **速度排班的价值取决于资源约束**。[GPU 对照](evaluation.md#gpu-新种子对照)中，方向拉齐在相同通信和计算步数下持续提高得分。速度排班减少等待，允许更多同步，终点得分和尾部代理平均更高，代价是传输次数增加。保留 `cycle_polar` 作为随机分组强对照。

## 最终报告要回答的问题

| 问题 | 采用的证据 | 能支持的结论 |
| --- | --- | --- |
| 服饰采集站点为什么需要边缘网关 | [相同终端消息的部署对照](evaluation.md#站点聚合放在哪里会影响-wan-开销)及两级流量 | 所选部署如何减少广域网负载，局域网承担多少通信 |
| 哪些改动带来收益 | [配对消融](evaluation.md#gpu-新种子对照)，另保留尾段平均的负例 | 分开说明云端更新的得分变化、排班节省的等待和增加的流量 |
| 方法冻结后能否复现 | 同一环境、同一测试种子组的终点评分及通信账本 | 报告均值、波动和适用条件，区分模拟时延与本机训练耗时 |

只有会影响方案选择或报告结论的问题才值得追加实验。若只在默认带宽下验收，就把结论限定到该场景。若要比较慢回传，先确定一个带宽条件再跑配对对照。

## 相关工作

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
