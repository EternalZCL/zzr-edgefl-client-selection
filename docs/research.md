# 研究问题和实验选择

## 任务

以多站点服饰图像分类为仿真场景。每个站点有若干采集终端，站点之间的商品类别占比和设备计算速度不同。每台终端保留自己的训练图像，站点网关先在局域网聚合，再通过共享回传链路与云端交换模型。用 Fashion-MNIST 模拟类别偏斜，未采集真实站点的带宽、时延或设备分布。模型更新仍可能泄露信息，本实验不提供形式化隐私保证。

研究问题是固定协同时间内的分类质量、尾部表现和通信代价能否同时改善。优先看终点 Macro-F1，再看最弱客户端的代理表现以及 WAN 与总流量。集中式训练可以帮助判断集中数据下的参考水平，不能当成同一时间预算下的上界。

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
- **以共享回传开销为主**，用 `lan16_polar_tailavg` 作为另一条低 WAN 对照。两批一同步的版本换来了一点质量提升，同时增加了回传流量。它们都保留尾段平均，本次移植未单独验证平均在 FP16 路径上的净收益。
- **下一轮先看可迁移性**。在同一设备环境和新开发种子下，复核强异构场景，再改变数据异构度或回传带宽，每次只改一项。优先比较上述候选与 FedAvg 及各自对照。观察精度、尾部客户端、达到目标分数所需的时间与流量，再冻结提交和测试方法清单。

正式报告应把分层结构的通信权衡、云端变换的同账本收益、尾段平均的失败条件分开说明。没有在真实网络上测量时延，也没有证明本地预设速度随时间变化时仍能达到同样的等待下界。

## 四位广域网增量的开发筛选

在 `2403929` 的 55,000 张图像训练池和新增样本量计费下，固定 CPU、α=0.1、180 模拟秒，在开发种子 1–4 重新比较。只读取训练与开放验证集。旧 12k 协议的筛选用于形成假设，不并入本次估计。

1. 稀疏上传会把许多小方向留到后续周期。若保留更多坐标比降低单坐标舍入误差更重要，非线性稠密四位上行 `polar_up4` 有望提高 `aligned_polar` 的终点 Macro-F1。用 `polar_up4_frame` 真实补齐到原上行帧长，判断匹配通信和训练量时的收益。逐次核对账本，验证补帧与紧凑版在两者均未退火时的增量和动量诊断。
2. 下发上一解码广播与当前云模型之间的差值可减小后期量化步长。用 `polar_down4` 检验下行单独作用，用 `polar_wan4` 检验双向同时压缩，报告节省的 WAN、增加的端侧训练与总通信量。终点评分相近时分别考虑得分和流量。

在[四位通信筛选](evaluation.md#四位广域网增量筛选)中，补足上行帧长后仍保留了几乎全部分数收益。相同的时间与步数下，改变上传表示就能改善结果。稠密发送让更多坐标有机会当轮到达，这与结果相符。当前对照同时改变稀疏度和量化级，无法把收益全部归因于减少延迟。

双向压缩在本组的平均分最高且 WAN 流量最低，保留 `polar_wan4` 作为新开发种子复验的主候选。单下行缩短了通信时间，分类得分却只在部分种子提高。保留 `polar_up4` 对照下行增益，另用 `polar_up4_frame` 核实上行表示的作用。双向方案总流量略升，不能把 WAN 节约解释成所有链路都节流。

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
