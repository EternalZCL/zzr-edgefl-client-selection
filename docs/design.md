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
- `worst20_client_acc`：按各客户端训练类别分布加权评测集的各类召回率，取客户端代理准确率最低 20% 的均值；它是 Non-IID 公平性的代理指标，不是各客户端独立测试集的实测准确率。
- `wan_mb` / `total_mb`：累计广域网通信量与总通信量（MB）。
- `time_to_75_s`：曲线首次达到 `0.75` Macro-F1 的模拟耗时。

## 4. 可选上传编码（`tracks/quantization.py`）

`combined` 默认仍是 Top-15% FP16 + 误差反馈。`uplink_format="dense_int8"` 是保留的实验选项（本轮复验未支持其成为主候选）：每个张量用其绝对最大值/127 作为对称量化尺度，舍入到有符号 int8；每张量真实编码 4 字节 float32 尺度、4 字节 int32 零点和 N 字节数值。云端从这些字节解码，边缘保留原更新与解码更新的差作为误差反馈，不上传残差。

38,282 参数、8 张量对应每边缘 38,346 字节。运行时验证实际编码长度与 `dense_bytes(bits=8)` 的计费相同；云到边和端到边仍传 FP32，其他训练参数和账本未改变。诊断曲线只记录已有聚合更新、历史速度和参与人数，不作为算法反馈。

Top-K 编码仅实现 FP16/FP32。显式拒绝未实现的 4/8 位值，避免把实际 float32 数值按低比特收费；已有默认 FP16 路径不受影响。

## 5. 可选输出参数平均

`average_from_fraction=0.75` 让服务器平均模拟时间达到 135s 后已收到的云模型参数，作为评测与最终输出。训练模型、客户端下发模型和服务端动量仍沿原轨迹推进；平均模型不参与后续训练，不增加 SGD 或任何链路消息。服务器只额外维护一个参数和向量及计数。额外的服务器向量运算遵循现有协议（账本不计服务器算术耗时），真实运行耗时仍记录；不得将此解释为零实际计算。未达到窗口时输出当前训练模型。

## 6. 可选云端步幅退火

`decay_server_step=True` 将云端更新改为 `w_next = w + scale(t) * velocity`，其中 `scale(t) = min(1, 2 * (B-t)/B)`，`t` 为已计费的当前模拟时间。前半程沿用原步幅，后半程线性减小，动量和本地 SGD 配置保持原值。该策略只依赖公开时间账本，不读取验证成绩；诊断记录每轮实际比例。共享成本公式、同步预算和模型均不改变。

## 7. 可选本地步数调度

`local_step_policy="matched_time"` 只读取账本公开的计算倍率，以中位倍率和参考步数 10 确定各客户端整数步数（默认 25/10/4，仍受 40 步上限约束）。`"short"` 把所有客户端设为其中最小的 4 步。相同的步数字典同时传给账本和实际本地 SGD；上传仍是全量 FP32，字节不减免。边缘在聚合前把客户端相对锚点的增量乘以 `10 / 实际步数`，避免多做步数直接改变客户端的首阶权重；模型与本地 SGD 学习率不变。

更多本地 SGD 和同步是使用原模拟预算下的快设备空闲能力，并非减少或漏记成本。CPU 单机串行模拟的真实耗时可能增加，不能由模拟预算内更高分数推断真实硬件加速。

`combined_short_decay` 是固定公开入口，等价于 `run_combined(local_step_policy="short", decay_server_step=True)`。这里继承 combined 的参考步数 10（供归一化用），默认速度档位下实际训练为 4 步；共享配置中的 `training.local_steps=12` 仍供传统云—端基线使用。实验日志的共享配置、方法覆盖参数、源代码默认值共同定义一次运行，不能把配置中的 12 误读为该候选的实际步数。
