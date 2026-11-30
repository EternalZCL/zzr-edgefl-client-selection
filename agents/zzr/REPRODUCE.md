# zzr 三轮研究复现入口

所有命令在仓库根目录使用已有的锁定 uv 环境执行，不重新校准 B/LR/costs，不重新预处理数据。只允许 development + search_validation。缓存需要原本机 data/processed/hapt-v1；loader 会验证每个允许缓存的数组哈希。

## 查看与核验已有结果

```powershell
uv run --locked --exact python agents/zzr/analyze.py r1-diagnosis-v1
uv run --locked --exact python agents/zzr/analyze.py r2-batching-v1
uv run --locked --exact python agents/zzr/analyze.py r3-replication-v1
uv run --locked --exact python agents/zzr/reporting/summarize.py
uv run --locked --exact python agents/zzr/reporting/validate_mechanism.py
```

前四条读取本轮摘要和工件，重新生成 CSV/JSON 并逐一核验 ZIP SHA256。最后一条核验同构模型/轨迹完全一致、100轮时每人20次参与和客户端 minibatch RNG 一致；不是重新训练，不增加实验数。

## 原始活动与精确代码

| 轮次 | 源码提交（完整SHA保存在每条runs记录） | 原始命令 |
| --- | --- | --- |
| 1 | f1733bc | `uv run --locked --exact python agents/zzr/run_study.py agents/zzr/configs/round1.json` |
| 2 | acfeaa9 | `uv run --locked --exact python agents/zzr/run_study.py agents/zzr/configs/round2.json` |
| 3 | 222c5b4 | `uv run --locked --exact python agents/zzr/run_study.py agents/zzr/configs/round3.json` |

原始命令要求源码与该提交一致，严格拒绝混用后改代码。第1轮的源码适配器后来增加了新策略的计费证据检查，所以在当前checkout重跑第1轮请使用下面的新增活动流程，或在独立checkout检出f1733bc。不要为了复现而覆盖当前工作区或用户未提交文件。
原活动存在complete终态时会跳过；未终态有checkpoint会恢复；失败终态需要另建活动版本，不覆盖记录。

## 在当前代码下重新训练，保留原记录

例如完整重跑第2轮（第1/3轮同理替换source与新的唯一ID）：

```powershell
uv run --locked --exact python agents/zzr/reporting/prepare_replay.py agents/zzr/configs/round2.json --campaign-id r2-replay-local-v1
git add agents/zzr/configs/r2-replay-local-v1.json
git commit -m "experiment(zzr): freeze local replay of round two"
uv run --locked --exact python agents/zzr/run_study.py agents/zzr/configs/r2-replay-local-v1.json
```

先提交源码和精确清单，再训练。若 Git 未设置身份，本轮曾仅在单条 commit 命令用 `-c user.name='Zhuoran Zhao' -c user.email='2996078603@qq.com'`（取自 main 初始提交），未改全局 Git 设置；使用者应采用自己的既有身份。重复同一种子只算复现，不能增加独立 n。

## 工件及可移植性

- `agents/zzr/runs/*.json`：不可变终态摘要，含commit、配置/协议/数据/成本哈希、种子、阶段、计费和工件SHA。
- `artifacts/zzr-r*/artifacts.zip`：真实本机逐轮日志、精确配置、成本、checkpoint、开放验证摘要；新策略还包含完整开销证据。仅本地可取，未上传。
- `agents/zzr/evidence/combined.json`：跨轮完整配对差、统计摘要和全部工件清单。
- `policy.py`：速度分档、每周期一次的等参与策略，`group_by_speed=False`为同随机数/同计费控制；不读取损失、标签或验证分数。
- 依赖保持仓库 `.python-version`/`pyproject.toml`/`uv.lock`；uv0.12.23、CPython3.11.17、CPU Torch，线程设置由共享 runtime 控制。

## 检查

```powershell
uv run --locked --exact python scripts/check_environment.py
uv run --locked --exact python scripts/check_repo.py --require-ready
uv run --locked --exact python -m unittest discover -s tests -v
uv run --locked --exact python -m unittest discover -s agents/zzr -p test_iteration.py -v
uv run --locked --exact python scripts/sync_leaderboard.py --check
```

共享主榜仅认可原预注册11/22/33种子集合，新增6个开发种子单独报告，不修改主榜聚合规则，不晋级Champion。已有确认/测试已被历史研究使用，不能作为本轮新独立验证。
