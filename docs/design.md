# 执行契约与配置语义 (`docs/design.md`)

## 1. 云-边-端三层系统模型

- **任务与模型**：`Fashion-MNIST` 10 分类任务，`SmallCNN`（2 层卷积 + 自适应池化 + 2 层全连接，无 BatchNorm，共 38,282 参数，float32 约 153 KB），定义见 `core/model.py`。
- **数据划分与隔离**（`core/dataset.py`）：
  - 从官方 60k 训练集确定性保留 5,000 样本作为平衡验证集 `val`（每类 500 样本，与训练种子无关）；官方 10k 测试集保留为 `test`。
  - 从剩余训练集中按类别平衡抽取 `train_samples`（默认 12,000），再按运行 `seed` 生成 Dirichlet($\alpha$) Non-IID 划分分配给 `num_clients=24` 个终端（保证每终端不少于 `min_samples_per_client=40`）。
  - 24 个终端均分归属 `num_edges=4` 个边缘服务器（每边缘 6 个终端）。
  - `RunContext` 仅向算法暴露 `client_train`、`edge_clients`、`accountant`、`initial_model` 与只写的 `record_checkpoint(model)` 回调，不暴露 `val_data` 或 `test_data`。

## 2. 通信与时间记账契约（`core/network.py`）

所有方法在同一模拟时间预算 `system.time_budget_s`（默认 `180.0s`）下竞争，单次同步中每客户端本地步数不超过 `max_local_steps_per_sync=40`。

- **异构算力**：终端按 `compute_multipliers: [1.0, 2.5, 6.0]` 均分快/中/慢三档（映射仅由 `seed` 决定，与数据标签无关），单步模拟计算耗时为 `base_step_time_s * multiplier`（基准 `0.015s`）。
- **两级网络**：
  - 端 ↔ 边（LAN）：上行 `50 Mbps`、下行 `100 Mbps`、RTT `10 ms`，各活跃边缘节点并行执行，单轮取最慢活跃边缘耗时。
  - 边/端 ↔ 云（WAN）：共享总上行 `5 Mbps`、共享总下行 `10 Mbps`、RTT `80 ms`。
- **字节计费口径**：
  - `dense_bytes(state, bits)`：按 `ceil(total_params * bits / 8)` 计费，`bits < 32` 时每张量附加 8 字节缩放元数据。
  - `sparse_bytes(k_nonzero, total_params, value_bits)`：同时计入数值字节、索引字节（参数量 ≤65,535 用 2 字节 uint16，否则 4 字节 uint32）与 16 字节包头。
  - 额外控制变量（如 SCAFFOLD）或辅助向量均按相同口径计入对应链路字节与传输时延。
- **预算截断**：任意 `charge_*` 调用若会超出 `time_budget_s`，返回 `False` 且不提交该轮，算法结束并返回当前全局模型。

## 3. 评测指标（`core/evaluator.py`）

- `macro_f1`：平衡 `val`/`test` 上的 10 类 Macro-F1（主指标）。
- `accuracy`：全局准确率。
- `worst20_client_acc`：按各客户端本地类别分布加权计算每客户端在评测集上的期望准确率，取最差 20% 客户端均值（衡量 Non-IID 公平性）。
- `wan_mb` / `total_mb`：累计广域网通信量与总通信量。字段名沿用MB，计算实际除以1024²，数值单位为MiB；本文结果沿用同一口径。
- `time_to_75_s`：曲线首次达到 `0.75` Macro-F1 的模拟耗时。

## 4. ghj融合稳定性机制

`tracks/combined.py`保留原默认行为，另外提供可独立消融的两个开关：

- `momentum_mode="aligned"`：只使用已计费上传的聚合更新与云端历史速度，按二者余弦相似度的正部缩放原动量系数0.7。方向相反或正交时清除旧动量。
- `cloud_downlink_bits=16`：云下行按共享dense_bytes(...,16)口径计费（包含每张量8B元数据），边缘实际接收FP16再转回float32的模型；端边训练与上行稀疏FP16格式保持原值。云端保留FP32主模型。

`tracks/temporal_average.py`提供尾段平均：从固定模拟预算B/2开始，在每次已完成云同步后等权平均云端模型，
作为预测/评测模型；边缘广播与训练仍沿用原模型，所以不增加本地SGD、上传消息或模型下发。
起点由预算决定，不读取验证分数、不挑最佳轮次。每个检查点也评测当时的平均模型，与最终返回模型一致。
该方法复用原RunContext与融合训练逻辑，没有修改core、baseline或默认配置的公平评测规则。

## 5. ghj端边通信与同步间隔消融

融合函数新增`lan_bits=16`开关，默认仍为32。端边下行先将边缘模型转FP16再还原FP32，
客户端的SGD与近端正则锚点均使用此实际接收模型；客户端上传模型也经过相同转换后才参与边缘加权聚合。
上下行均按共享`dense_bytes(...,16)`计入字节与时延，包含现有每张量8B元数据。云端与边缘主状态仍保留FP32。
没有将量化误差作为额外全精度消息发送，云上行TopK与误差反馈机制保持不变。

固定云下行FP16与B/2尾窗平均，比较`lan_bits`为32/16、`edge_rounds_per_cloud`为3/2的2×2组合。
配置`configs/ghj_lan_experiment.json`在开发运行前确定选择规则及确认种子：主条件开发均值相对上一轮对照
最多下降.01、最差种子最多下降.02，在合格者中选择总通信最低的方案；其他alpha仅作敏感性检查。
确认使用新种子201—205，但仍复用此前评测过的官方test图像，只是新的划分/初始化/算力映射重复，
不构成新的未见数据集。最终候选和源码哈希在`configs/ghj_lan_selection.json`冻结后才执行确认。
