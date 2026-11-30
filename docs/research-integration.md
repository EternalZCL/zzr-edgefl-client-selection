# 2026-11-30 研究成果整合

用户明确授权将所有已发布研究合并到main。本次整合的源为：

- zzr个人分支 `agent/zzr`：`5a42b8256332de5d78c8639efe7fd0b4376cbef8`。
- ghj研究分支 `codex/ghj-research-completion`：`80810c2e876d59da5a63b4d727d430ed30f73ce0`。
- 原main：`fc61c15d9c2cbe27d5a2bf787e4c0f6ca1bfa99a`。

两研究分支共享祖先d24760b；各自新增改动没有同名文件交集，Git自动合并无文本冲突。整合保留两条历史，不squash、不覆盖实验摘要、不删除来源分支。zzr原课程要求文件的本地未提交修改不纳入整合。

## 数值与证据边界

共享训练代码、协议、成本、模型、数据划分与依赖保持zzr已验证v10；ghj新增补充实现位于个人目录，并增加6项兼容性测试。本次不新建科研清单、不重跑正式研究、不重新读取确认/测试结果来调参。短程训练、恢复、数据隔离和单元测试只用于整合验收。

普通不可变记录：zzr390、ghj372，共762。ghj另60条补充记录位于agents/ghj/sensitivity/runs，不进入普通开发主榜。上述含历史版本、基线重放和partial，不能当作822个独立科研重复。共享视图由原脚本生成，Champion保持不变。

## 历史复现入口

- ghj原研究与60行补充：在独立干净checkout检出80810c2，再按其README/交付说明恢复工件与运行。补充计划冻结的源为4d83c00，当前main的v10故意不满足旧v3冻结校验；不要改旧plan的哈希绕过保护。
- zzr：以每条run的git_commit及对应roundN.json为准；第31轮源为39e06b4，完整暂停检查点b7a0486。见agents/zzr/REPRODUCE.md、CONTINUATION_RESULTS.md和HANDOFF.md。
- 所有已发布终态不可覆盖。已有数据集的确认/测试被此前研究消费，换代码分支或随机种子不会使它重新独立。
- 本仓库保存源码、配置、报告和紧凑摘要；大体积原始数据/模型/NPZ仍使用各自工件交付途径。本地artifact_uri不是远端下载地址。

zzr研究继续暂停；成果整合不代表获得稳定Macro-F1提升或自动晋级Champion。当前仍没有稳定超过预选SCAFFOLD的研究结论。

整合核验结果保存于docs/validation/research-integration-20261130.json；远端合并和CI以PR实际状态为准。
