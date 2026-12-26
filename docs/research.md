# 研究问题和实验选择

## 任务

以多站点服饰图像分类为仿真场景。每个站点有若干采集终端，站点之间的商品类别占比和设备计算速度不同。每台终端保留自己的训练图像，站点网关先在局域网聚合，再通过共享回传链路与云端交换模型。用 Fashion-MNIST 模拟类别偏斜，未采集真实站点的带宽、时延或设备分布。模型更新仍可能泄露信息，本实验不提供形式化隐私保证。

研究问题是共享回传带宽受限、终端速度和数据分布不同时，怎样在固定时间内提高分类质量，代价是多少。主指标为终点 Macro-F1，同时报告准确率、WAN 与总流量。用可用模型的时间平均得分、稳定达标时间和最弱客户端的代理表现解释差异。集中式训练提供集中数据下的参考水平，不能当成同一时间预算下的上界。

## 为什么选择这些组合

先验证压缩、排班和优化机制各自的收益，再用同一组机制比较两站缓冲与流水直连。用[同一工作量](evaluation.md#固定训练步数与通信量)考察更新时机，用[同一时间预算](evaluation.md#带宽和拓扑)考察实际可完成的训练量与模型质量。

<details>
<summary>基础组合的筛选思路</summary>

| 问题 | 固定的条件 | 只改变什么 |
| --- | --- | --- |
| 云端方向拉齐和尾段平均是否互补 | INT8、三批一同步、速度配对、短步数与时间退火 | 两项各开关一次，形成四格对照 |
| 减少流量的主要来源是什么 | FP16 云下行、固定后半程平均、每端 10 步、普通随机抽样 | 先只把端边 FP32 换为 FP16，再只把同步间隔从三批缩为两批 |
| 方向变换能否迁移 | 两批一同步的 FP16 方案，保持原排班和平均规则 | 只加方向拉齐 |

尾段平均只影响评价模型，可以抑制末段波动，也可能保留了过早的模型。时间退火本身已缩小后期步幅，二者能否叠加需要实验判断。对每个种子先求“已有方向拉齐时加平均的变化”，再减去“未拉齐时加平均的变化”。这一交互差值描述平均的边际收益如何改变，不能单独说明组合超过了最好的单项。

同步间隔缩短会改变云端更新次数、每次聚合的参与人数和流量。把它与端边位宽同时改变，会混淆节流来源。速度配对要求三批正好覆盖六台终端，直接换为两批又会改变覆盖规则，因此在两批条件下保留普通随机抽样，仅迁移云端变换。观察到两批方案的 WAN 增幅后，额外在三批方案上应用同一变换，检验在较低 WAN 下能否保留收益。这是针对现象追加的对照。

</details>

### 云端何时更新

[课程任务](course-requirements.md)给出了 FedAvg 起点，未要求所有站点同步。收齐四站可减少旧模型更新与站点参与偏差，逐站处理能让快站提前开始下一轮，两站缓冲介于其间。参考 [FedAsync](https://arxiv.org/abs/1903.03934) 的版本滞后问题与 [FedBuff](https://proceedings.mlr.press/v151/nguyen22b.html) 的缓冲思想，本项目把聚合单位设为站点，在同一套网关训练、压缩和云端动量下比较更新时机。分别考察网关就绪后等组发包、网关立即发包后在云端凑组两种时机，保留相同的组内加权规则。两者都只借鉴已有论文的部分机制。

参考 [Oort](https://www.usenix.org/conference/osdi21/presentation/lai) 对达到目标质量所需时间的关注，比较时同时看达标时间、整条曲线和限时终点。一个云更新纳入的站点数可能不同，需要同时报告本地计算与收发字节。首次越过阈值也可能随后回落，曲线检查只能描述有限预算内的经验收敛。

[Server Averaging](https://arxiv.org/abs/2103.11619) 研究了多个历史模型的周期平均，[Morales-Brotons 等](https://arxiv.org/abs/2411.18704) 分析了权重指数移动平均对学习动态的影响。这里利用预测和训练可以分开这一点。云端只需要多保留一个模型，就能比较不同平滑窗口对中途预测的影响。窗口太短会保留部分站点轮换造成的波动，太长又会使预测跟不上训练。

[CA²FL](https://proceedings.iclr.cc/paper_files/paper/2024/hash/464c70add1e8119c4301de4e1dde17b4-Abstract-Conference.html) 用最近更新做异步校正，[FedStale](https://arxiv.org/abs/2405.04171) 研究参与不均下新旧更新的混合权重。这里在网关层比较原更新、半量校正、全量校正。缓存保留的是已经过稀疏量化的站点增量，时间延迟和量化误差都会进入下一次校正。[默认条件对照](evaluation.md#已上传增量的缓存校正)中收益不稳定。

### 谁负责聚合

[HFEL](https://arxiv.org/abs/2002.11343) 将设备接入哪个网关与计算通信资源分配放在一起考虑。[HiFlash](https://arxiv.org/abs/2301.06447) 组合站内同步和边云异步，进一步调整陈旧度与设备归属。[CSAHFL](https://www.ijcai.org/proceedings/2025/621) 还关注两层聚合各自的数据偏斜。这些工作提示，给网关更多并行机会、改变站点分组与引入边缘聚合会同时影响实验结果。

这里固定物理站点与终端归属，给直连也开放批间并行。比较两条路径时，先用相同的模型、低秩上传和版本降权，在已知链路上[预估会完成多少次更新](design.md#开训前选择拓扑)。规则只针对固定网络下的初始部署。再单独考察设备速度不变、数据划分改变时的选型效果，辨别系统吞吐与训练质量在哪些条件下会分离。

### 终端类别分布偏斜

[Zhang 等的 FedLC](https://proceedings.mlr.press/v162/zhang22p.html) 和 [Legate 等的重加权交叉熵](https://proceedings.mlr.press/v232/legate23a.html) 都关注本地类别不完整时训练目标的偏移。这里借鉴 [Menon 等的对数先验调整](https://arxiv.org/abs/2007.07314)，只在客户端训练时给分类分数加平滑类别频率的对数，考察其能否缓解标签偏斜。另按客户端已付费上报的样本数校正批间贡献，单独评估数量差异。两者的作用对象分别是训练损失和增量权重。

### 压缩下行的条件

[DoCoFL](https://proceedings.mlr.press/v202/dorfman23a.html) 讨论了设备可能只参与一次、无法持续保留旧模型时的下行压缩。本项目的 24 台终端反复参与，网关和终端可共同缓存每台设备最近一次收到的模型，直接压缩后续差分。每份缓存含 38,282 个 FP32 参数，设备多存约 150 KiB，单个网关为六台设备多存约 897 KiB。更换设备、丢包或清除缓存后需要重新建立共同起点。

[Ternary Weight Networks](https://arxiv.org/pdf/1605.04711) 给出以平均绝对值确定三值阈值的近似规则，[稀疏三值压缩](https://arxiv.org/abs/1903.02891) 将低精度消息与残差累积用于联邦训练。本项目用双位图或每字节五个三值符号表示分块增量，在两级链路分别比较下行差分、上行压缩和终端误差反馈。网络参数本身仍用 FP32 训练。

### 从矩阵结构压缩更新

[PowerSGD](https://proceedings.neurips.cc/paper/2019/hash/d9fbed9da256e344c1fa46bb46c34c5f-Abstract.html) 用低秩矩阵近似梯度，[FedKD](https://www.nature.com/articles/s41467-022-29763-x) 在联邦训练中按奇异值压缩通信内容。本项目聚焦一次客户端训练产生的最大矩阵增量。全连接层单样本梯度是外积，若干本地小批次可能集中在少数方向上。先在真实客户端增量上测量截断误差，再用同样的固定秩和 8 位因子分别替换直连和网关的终端上传。矩阵重建误差只描述当前上传。多次训练还要考虑此前舍弃的方向、更新次数和参与顺序。终端误差反馈在[逐项压缩](evaluation.md#分开压缩上行和下行)上表现不佳，换成[低秩上传](evaluation.md#低秩上传与链路位置)后重新比较。误差能否在后续参与时补回，需结合编码和拓扑判断。

### 直连基线的强度

[Hsu 等](https://arxiv.org/abs/1909.06335) 研究了非独立同分布视觉数据上服务端动量的作用。保留原始 FedAvg 检验基础实现，同时让[强化直连](design.md#强化直连对照)复用相同的本地短步、差分压缩、动量、方向变换和预测平滑。直连若已能用很低的总通信获得接近的得分，网关的价值就要放在共享回传受限等具体条件下解释。

[Keçeci 等](https://arxiv.org/abs/2206.07631) 研究了按计算速度分组、在等待慢端时安排其他终端传输的做法。为分清站内聚合和链路重叠的贡献，这里也给直连加入批间流水。保留每轮 8 台的成员与顺序，比较串行、批间重叠、重叠后按版本差降权。提前发送可能使用较旧的模型，单看完成步数会漏掉这项代价。

## 当前取舍

- **强参照**。保留 `aligned_polar` 和 `compact_aligned` 对照方向变换。固定后半程平均在这条训练路径上持续回退，先不叠加。
- **通信取舍**。固定时间内 `lan16_polar_tailavg` 的 WAN 流量较低。固定流量时，两个方案的排序随上限变化，见[验证曲线分析](evaluation.md#fp16-端边传输与同步周期)。FP16 路径上尚未单独验证平均的净收益。
- **速度排班的价值取决于资源约束**。[GPU 对照](evaluation.md#gpu-新种子对照)中，方向拉齐在相同通信和计算步数下持续提高得分。速度排班减少等待，允许更多同步，终点得分和尾部代理平均更高，代价是传输次数增加。保留 `cycle_polar` 作为随机分组强对照。
- **两级上行压缩**。[网关聚合](evaluation.md#站点聚合放在哪里会影响-wan-开销)减少进入 WAN 的消息数。只压缩边云上行时，更多同步会推高端边总流量。终端上传[分块 INT4 增量](evaluation.md#分块-int4-增量)可以省去 Top-K 选取，缩短本机实验时间。单独替换时观察到最弱两类得分回退，后续比较需继续关注。
- **云端下行与网关更新**。默认带宽下，`aligned_polar_delta4` 的主要收益是节流。[回传受限时](evaluation.md#共享回传受限时的表现)，节省的时间可用于更多训练，但总通信可能上升。网关延后放大增量的 `uplink_scale_delta4` 在相同传输量下有更好的早期表现。
- **异步取舍**。[按相同步数和字节比较](evaluation.md#固定训练步数与通信量)，两站缓冲更早完成，终点通常更高。它减少等待，也改变了云端更新次数、站点参与比例和版本差。固定减半已取得大部分终点收益，按上报频率再校正权重的收益随种子变化。
- **类别偏斜**。[固定各设备样本数](evaluation.md#分开观察类别偏斜和样本量不均)后，打散标签偏斜的收益大于随后均分样本的收益。仅按本地频率校正损失改善了部分条件下的训练早期，终点没有稳定提升。
- **中途预测**。[逐次更新评分](evaluation.md#逐次更新观察收敛)显示，首次达到阈值更早的方案也可能更晚稳定。比较相同终点预算下的可用模型平均分、首次达标和维持达标的时间，保留未达标次数。
- **部署选择**。[同预算链路对照](evaluation.md#带宽和拓扑)支持在共享回传较弱时采用两站缓冲。默认带宽下，批间流水并按版本降权的直连较早稳定达标，同步直连节省总通信。给两种部署都开放跨批次重叠后，网络条件仍会改变排序。开训前可以[预测完整云更新次数](design.md#开训前选择拓扑)。[中间带宽复核](evaluation.md#开训前能否选对路径)中，即使排程预测准确，数据划分变化也能改变得分排序。两条路径的吞吐接近时，优先考虑 WAN 和总流量哪项更受限，保留按更新次数选择的策略作为实验对照。
- **时间、流量和收敛。** [固定带宽下的流量对照](evaluation.md#相同时间和回传流量上限)显示，直连在 32 MiB 时早期领先，网关终点更高。部署时应区分终点效果、训练期间平均效果和满足最低分的时长。回传流量紧张且关注终点时优先考虑网关，局域网也受限时还要比较总流量。提高单次访问的计算量前，先确认本地更新幅度是否随之增大。
- **报文封装。** 弱回传下[紧凑封装](evaluation.md#弱回传下缩短报文还是减少训练)在直连和网关都能减少流量，终点提升不稳定。对已量化的同一份下行消息，紧凑封装不再引入额外量化误差。全程收益取决于节省时间后执行的更新。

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
