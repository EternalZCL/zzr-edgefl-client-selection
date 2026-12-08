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

## 3. 核心参考文献

1. McMahan et al., *Communication-Efficient Learning of Deep Networks from Decentralized Data* (FedAvg), AISTATS 2017.
2. Li et al., *Federated Optimization in Heterogeneous Networks* (FedProx), MLSys 2020.
3. Karimireddy et al., *SCAFFOLD: Stochastic Controlled Averaging for Federated Learning*, ICML 2020.
4. Liu et al., *Client-Edge-Cloud Hierarchical Federated Learning* (HierFAVG), ICC 2020.
5. Stich et al., *Sparsified SGD with Memory* (Error Feedback), NeurIPS 2018.
6. Reddi et al., *Adaptive Federated Optimization* (FedAdam / FedYogi), ICLR 2021.
7. Wang et al., *Tackling the Objective Inconsistency Problem in Heterogeneous Federated Optimization* (FedNova), NeurIPS 2020.
8. Acar et al., *Federated Learning Based on Dynamic Regularization* (FedDyn), ICLR 2021.

## 4. ghj的本轮机制判断

按用户说明，本轮从zzw用Gemini重建的`fce08d9`继续迭代。先检验更新方向约束动量与FP16云下行，
发现压低动量或仅减少下行字节都降低主条件开发质量，不能把更小种子标准差本身当作成功。

进一步采用固定后半预算云模型平均：不反馈到训练、不读取val决定起止、不增加通信或SGD。
它利用已有轨迹降低末次非IID更新带来的波动，与随机权重平均/Polyak型迭代平均思想有关，
但这里是云端已聚合模型的固定时间窗推断平均，不声称新的通用收敛结果。
FP16与平均相结合在开发种子1/2上优于原融合版，说明节省通信后的新增迭代需要配合输出稳定化，
不过当前证据不足以把该现象推广到所有划分。数值和反例集中维护在evaluation.md。

继承来源：原融合方案、TopK+误差反馈与分层训练均直接复用zzw/Gemini底座。
新增点为可消融的方向约束、实际FP16下行解码和云端固定尾窗平均；不修改共享训练、数据划分和记账底座。

## 5. 端边通信与同步频率的机制解释

上一轮降低WAN后，同预算可进行更多边缘训练，总通信反而略增。本轮在相同云下行与尾窗平均基础上，
对端边双向模型使用实际FP16传输，并将云同步间隔作为单独消融因素。固定2×2开发比较显示：
LAN精度带来主要的总流量节省；缩短同步间隔则以更频繁的云通信换取更少的边缘连续更新与略低的总通信。
所有方案仍通过共享记账器支付模拟传输时间，不能将流量下降直接解释为真实设备耗时同比下降。

本轮选择目标显式包含总通信，候选不是单纯追求最高F1。开发门槛的质量容差只是选取规则，
不构成非劣效性统计保证；确认结果需要同时呈现F1、尾部客户端指标、LAN与WAN。
如果WAN是实际部署的硬约束，上一轮方案仍有价值；只加LAN FP16并保留3轮云同步的开发方案
是另一候选，但当前不根据新测试表现事后切换方法或补称它通过了测试。
数值、配对确认与限制集中见evaluation.md。

五新种子确认支持节省总通信的折中判断：总体F1与上一轮接近，但尾部客户端准确率下降，WAN增加。
少量重复下均值接近不等于统计等效，也不支持公平性改善的主张。若后续继续研究，应先在开发val上
考察端边带宽变化或WAN预算约束如何改变这一折中；201—205既已打开，就不再当作新候选的未见确认种子。
