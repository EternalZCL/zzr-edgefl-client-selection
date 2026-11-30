# ghj：核心测试后的稳健性扩展

本目录保存2026-11-30固定的60次补充实验：3个冻结方法 × 4个条件 × 5个原正式种子。
方法为Uniform、开放验证阶段预选SCAFFOLD、原冻结等待覆盖候选。条件依据原规划6.5节，
涵盖训练数据散度较大的用户更慢/更快、Dirichlet(.3)训练标签偏斜、另一组1/2/4耗时倍率。

**状态：60/60完成，60份工件校验通过。** [全部报告](报告.md)、[CSV](results.csv)、[机器结果](results.json)、
[恢复验收](recovery-validation.json)、[质量检查](validation.json)。

![四条件完整结果与逐种子配对差](sensitivity-overview.png)

核心研究的175次正式测试已经完成且结果可见；新增条件是在这之后固定的。
因此这些是探索性稳健性证据，不能冒称235次均在初始测试前预注册，也不能当作独立确认。
不得利用补充结果重新选择候选、基线、学习率或主要条件。原核心主条件负结果保留。

共享数值核心、原协议与开发排行榜不改。补充runner只在独立加载的原simulator模块实例中注入
明确的设备元数据映射；训练/聚合/计费/预算/恢复代码均继承原版本。
映射、训练数据内容哈希和补充计划哈希进入每次检查点身份。
该注入不修改共享模块的全局函数，测试验证同映射时原版与补充版轨迹及权重一致。

运行前要求：按项目锁定环境执行，先freeze，再将代码、测试和plan.json提交Git。
原代码、候选、配置、依赖、数据清单与补充代码的逐文件哈希均冻结在plan.json。
首次v1计划在执行前发现Windows数据重建写入CRLF，而Git存储LF的可移植性问题。
v1没有执行实验，原计划保存在plan-v1-not-executed.json；v2只统一文本哈希换行规则，
实验方法、参数、种子和60行矩阵均不变。全部实验使用修正后提交的v2计划。

```powershell
uv tool run --from uv==0.12.23 uv run --locked --exact python agents/ghj/sensitivity.py freeze
git add agents/ghj/sensitivity.py agents/ghj/sensitivity tests/test_ghj_sensitivity.py
git commit -m "experiment: freeze ghj post-core 60-run sensitivity analysis"
uv tool run --from uv==0.12.23 uv run --locked --exact python agents/ghj/sensitivity.py run
uv tool run --from uv==0.12.23 uv run --locked --exact python agents/ghj/sensitivity.py report
```

已有plan.json时不要再freeze。同一run命令核验并跳过已完成记录；仅对没有终态的活动从每50轮
原子检查点恢复。失败终态不覆盖、不删除，另立版本重试。所有四种条件都必须报告。
大工件保存在`artifacts/sensitivity-20261130-v2/`，不入Git；个人runs内只保存不可变终态摘要。
CSV、JSON与报告由report命令在核验全部60份工件SHA-256之后生成。
