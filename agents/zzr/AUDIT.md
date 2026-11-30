# zzr 本轮审计与预注册（2026-11-29）

## 起点与继承边界

远端 API 核实 main=fc61c15；草稿 PR #1 的 head=d24760b4c7d34694e2832a3aa6ec366157c716b6，仍 open/draft；Windows/Ubuntu Checks success。本地新分支 codex/zzr-three-round-research 从该 head 继承。ghj 已有 372 条终态、其中 175 次冻结测试，全部保留。既有确认/测试结论是历史背景，不用于本轮选择或调参。当前最强开发基线由开放验证 SELECTION.json 指定为 SCAFFOLD(server LR=1)，本轮不以测试分数换对照。

docs/course-requirements.md 的用户未提交改动完整保留，SHA256=3039a07b36cb122086b34390641649c4e5d5fa72f6b01387e314af367dad402c，另备份到 artifacts/zzr-three-rounds/course-requirements.preserved.md；不加入研究提交。main、ghj 分支及历史 runs 不改写。

## 公平性逐项检查

- 数据 loader 开发模式只打开 30 人训练和 20 人开放验证缓存，并逐个校验数组哈希；无确认/测试读取。本轮不重做预处理。检查原始窗口区间清单只用于审计边界，不读取保留标签。
- 按整记录/动作片段分割后切 128/128 无重叠窗口；训练拟合 z-score。客户端身份在近 IID 重分配后仍保留评价身份。
- 每轮 6 人、每人 4 步、batch16、SGD LR=.1、48→64→6 MLP、等客户端聚合均继承。
- 5 轮轮转预热计入 B；每次模型、控制变量真实序列化，预先检查完整轮成本，超预算不执行局部更新，回滚选择器状态；评分取最后完整轮而非最好 checkpoint。
- 随机源分离：初始化、每客户端 minibatch、选择器、速度映射；配对种子不代表所有算法看到同一全局 minibatch 轨迹，因为参与数不同。
- SCAFFOLD 额外控制通信、单步和服务器处理成本已计费；FedProx 各 mu 成本已修订。B=9.836224400345905，实际意义阈值=.005，成本与协议不改。
- 唯一接口信息为样本数、设备倍率、付费参与历史/损失；选择器不可接触开放验证标签或未选客户端当前损失。
- 新 runner 是 flbench/research.py 的工作区内适配：owner=zzr，显式拒绝非 development、训练超参数覆写；增加本工作区 Python/精确配置/活动提交检查，训练和计费仍调用原共享代码。使用原 publish_record 独占发布，不覆盖终态。
- 活动对应代码提交取最后改动该 manifest 的 Git commit；运行前检查该提交中的所有共享研究源码和本工作区 Python、精确配置。配置和代码必须先一起提交，记录实际完整 SHA，不用待定占位 SHA。

## 第 1 轮预注册

H1：最快优先提高完整轮数，但非最快用户仅预热/少量参与，代表性不足可能抵消吞吐。

H2：同步计费中的 max 使混速轮冗余等待。按速度相近者组批同时每个周期全覆盖，可在不偏置长期参与权重的前提下节省时间；但相邻轮数据相关性可能恶化收敛。若轮数不升或 Macro-F1 不优于配对对照，则对应收益假设不支持。

最小实验：Uniform、随机轮转、Fast(0)、Fast/Random(.5)、SCAFFOLD(1)、ghj 已冻结 coverage-1-.2；开发种子 11/22/33，主条件 natural_heterogeneous，全部完整 B，共 18 次。不搜新参数。额外观察各档参与数、CV、同步等待、末轮和 B/4 曲线。第 2 轮方向只依据这些开放证据与计费数学决定。

## 环境修复说明

未重新搭建已有项目/依赖。初次 uv run 检测到 .venv 对应托管解释器已不存在，uv 恢复同一 CPython 3.11.17；原 checkout .venv 与锁定依赖通过 check_environment。未升级锁文件或安装新实验依赖。
