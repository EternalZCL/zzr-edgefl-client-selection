# 研究思路与相关工作

选择[课程方向二](course-requirements.md)，模拟多个站点协同训练服饰分类器。终端保留图像。网关可以把多次本地更新合成一次回传，代价是增加站内通信，也可能让云端收到更旧的更新。问题在于**哪一段链路限制了训练，以及等待时间能否换成更早可用的模型**。

## 对照如何回答问题

| 问题 | 对照与判断依据 |
| --- | --- |
| 网关能否改善限时结果 | [限时训练](evaluation.md#限时训练)允许各方案用满预算。经典基线衡量整体差距。流水直连也能让传输与训练重叠，INT4 轮转直连进一步检验高吞吐的效果。 |
| 提升是否只靠做了更多训练 | [等训练量](evaluation.md#等训练量)统一终端访问量和本地步数。两站缓冲与四站同步还匹配了通信量，更新频率、站点组合和版本差仍会改变。 |
| 压缩和预测平滑各自贡献什么 | [两项消融](evaluation.md#两项消融)先换网关上传格式，再只换预测窗口。前者还改变到达顺序，后者应保持训练诊断和账单一致。 |
| 何时值得走网关 | [资源约束](evaluation.md#资源约束)分别改变回传速率和两级总额度。只看 WAN 会漏掉站内开销，只数云更新会忽略每次覆盖的训练量和模型新旧程度。 |

## 关键取舍

**聚合时机。** 等齐四站会让快站空等，逐站更新又可能放大陈旧信息的影响。采用两站缓冲，保留版本降权。[补充对照](evaluation.md#聚合与优化)中，固定减半也有竞争力，现有结果不能把收益全归给降权公式。

**压缩位置。** 模型的大部分参数集中在一个矩阵里，因此分别检验终端和网关的低秩编码。网关接收多批更新后重新求基。用相同传输耗时的对照区分重建误差和省时带来的训练机会。

**预测窗口。** 相同的云更新次数可能覆盖不同数量的终端访问。主对照按访问量匹配预测半衰期，同时观察首次达标和持续达标。平滑可以减少回落，也可能延后首次达标。

**部署选择。** 静态网络下，设备速度、消息长度和排班可用于估算训练机会。[选路反例](evaluation.md#预算与选路)表明，准确预测更新次数仍可能选错路径。动态切换还需核算带宽探测、模型重发和缓存衔接的成本，当前结果只支持比较固定部署。

## 相关工作

下列工作提供机制参考。项目固定终端归属，以站点报告为聚合单位，具体实现见[设计说明](design.md)。

| 主题 | 参考与借鉴 |
| --- | --- |
| 联邦基线 | McMahan 等的 FedAvg、Li 等的 FedProx 见[课程文献 3、4](course-requirements.md)。Karimireddy 等的 SCAFFOLD（ICML 2020）用控制变量校正漂移，额外向量也要计费。 |
| 分层与异步 | Liu 等的 HierFAVG（ICC 2020）及 [HiFlash](https://arxiv.org/abs/2301.06447) 讨论端边云协作。[FedAsync](https://arxiv.org/abs/1903.03934) 和 [FedBuff](https://proceedings.mlr.press/v151/nguyen22b.html) 分别启发版本降权与缓冲聚合。 |
| 训练效率 | [Oort](https://www.usenix.org/conference/osdi21/presentation/lai) 关注达到目标质量所需的时间。[Keçeci 等](https://arxiv.org/abs/2206.07631) 讨论按计算速度分组和传输重叠。 |
| 通信压缩 | [PowerSGD](https://proceedings.neurips.cc/paper/2019/hash/d9fbed9da256e344c1fa46bb46c34c5f-Abstract.html) 与 [FedKD](https://www.nature.com/articles/s41467-022-29763-x) 启发低秩上传。[稀疏三值压缩](https://arxiv.org/abs/1903.02891) 与 [DoCoFL](https://proceedings.mlr.press/v202/dorfman23a.html) 分别涉及量化误差补偿和下行缓存条件。 |
| 异构数据与预测 | [FedLC](https://proceedings.mlr.press/v162/zhang22p.html) 关注标签偏斜。[Hsu 等](https://arxiv.org/abs/1909.06335) 和 [Morales-Brotons 等](https://arxiv.org/abs/2411.18704) 分别为服务端动量和权重指数平均提供参考。 |
