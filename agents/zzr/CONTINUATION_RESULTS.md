# zzr 持续开发研究进展

目标仍为相同B下客户端等权Macro-F1稳定提高。尚无策略通过CONTINUATION.md预登记的新16开发种子稳定性检查；所有数字仅来自训练/开放验证。

当前已登记终态390条，complete=390，其他=0；包括最初三轮60条。ghj原372条全部属于继承成果，不计个人新增。

相对差均为同协议/成本/数据/场景/B/种子的canonical SCAFFOLD配对；不同协议不混榜。旧三种子的重复运行不是新增独立样本；同一开放数据上的种子复验不是新数据确认。

| 轮次 | 完成/登记 | 源提交 |
| --- | ---: | --- |
| round1 | 18/18 | f1733bc |
| round2 | 12/12 | acfeaa9 |
| round3 | 30/30 | 222c5b4 |
| round4 | 12/12 | 35078b8 |
| round5 | 6/6 | 916e968 |
| round6 | 15/15 | d14ad9d |
| round7 | 12/12 | a488490 |
| round8 | 9/9 | 11fc0cc |
| round9 | 12/12 | 820088f |
| round10 | 6/6 | 44355f0 |
| round11 | 12/12 | 1e361f4 |
| round12 | 9/9 | 0d54921 |
| round13 | 18/18 | ec78500 |
| round14 | 12/12 | 5313132 |
| round15 | 12/12 | 3864a27 |
| round16 | 12/12 | fb7800d |
| round17 | 6/6 | e927cf0 |
| round18 | 9/9 | dc7722b |
| round19 | 15/15 | 4eb2956 |
| round20 | 15/15 | 3d6ec4e |
| round21 | 12/12 | 63bca9c |
| round22 | 12/12 | 723c777 |
| round23 | 9/9 | 567e0b5 |
| round24 | 9/9 | 30751be |
| round25 | 15/15 | 3369be8 |
| round26 | 12/12 | 38e7495 |
| round27 | 15/15 | 59a6a82 |
| round28 | 12/12 | e91e3c0 |
| round29 | 18/18 | 643a26f |
| round30 | 12/12 | 8dd8742 |
| round31 | 12/12 | 39e06b4 |

## 全部配置的已完成结果

缺失配对用“—”，不补零；partial行不是完整预算性能结论。

| 轮次 | 方法 | 场景/保真度 | n | Macro-F1 | 配对差 | 正差数 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| round1 | fedavg_u_uniform | natural_heterogeneous/full | 3 | 0.889707 | -0.011897 | 0/3 |
| round1 | fedavg_u_round_robin | natural_heterogeneous/full | 3 | 0.894504 | -0.007099 | 0/3 |
| round1 | fedavg_u_fast_random | natural_heterogeneous/full | 3 | 0.885686 | -0.015918 | 0/3 |
| round1 | fedavg_u_fast_random | natural_heterogeneous/full | 3 | 0.898730 | -0.002874 | 0/3 |
| round1 | scaffold_uniform | natural_heterogeneous/full | 3 | 0.901604 | +0.000000 | 0/3 |
| round1 | ghj_coverage | natural_heterogeneous/full | 3 | 0.898593 | -0.003011 | 1/3 |
| round2 | zzr_fedavg_unbatched | natural_heterogeneous/full | 3 | 0.896811 | -0.004793 | 1/3 |
| round2 | zzr_fedavg_batched | natural_heterogeneous/full | 3 | 0.894800 | -0.006804 | 1/3 |
| round2 | zzr_scaffold_unbatched | natural_heterogeneous/full | 3 | 0.896484 | -0.005120 | 0/3 |
| round2 | zzr_scaffold_batched | natural_heterogeneous/full | 3 | 0.902646 | +0.001042 | 1/3 |
| round3 | zzr_scaffold_batched | natural_heterogeneous/full | 6 | 0.900209 | -0.000284 | 2/6 |
| round3 | zzr_scaffold_unbatched | natural_heterogeneous/full | 6 | 0.901447 | +0.000955 | 4/6 |
| round3 | scaffold_uniform | natural_heterogeneous/full | 6 | 0.900493 | +0.000000 | 0/6 |
| round3 | zzr_scaffold_batched | natural_heterogeneous/partial | 3 | 0.900489 | — | — |
| round3 | zzr_scaffold_unbatched | natural_heterogeneous/partial | 3 | 0.899366 | — | — |
| round3 | zzr_scaffold_batched | natural_homogeneous/full | 3 | 0.902021 | — | — |
| round3 | zzr_scaffold_unbatched | natural_homogeneous/full | 3 | 0.902021 | — | — |
| round4 | zzr_scaffold_history_mean | natural_heterogeneous/full | 3 | 0.900357 | -0.001246 | 1/3 |
| round4 | zzr_scaffold_history_rms | natural_heterogeneous/full | 3 | 0.903102 | +0.001498 | 3/3 |
| round4 | zzr_scaffold_history_none | natural_heterogeneous/full | 3 | 0.898103 | -0.003501 | 0/3 |
| round4 | zzr_scaffold_oort_original | natural_heterogeneous/full | 3 | 0.902725 | +0.001122 | 2/3 |
| round5 | zzr_scaffold_stratified_rms | natural_heterogeneous/full | 3 | 0.898420 | -0.003184 | 0/3 |
| round5 | zzr_scaffold_stratified_none | natural_heterogeneous/full | 3 | 0.899359 | -0.002245 | 1/3 |
| round6 | zzr_scaffold_class_match | natural_heterogeneous/full | 3 | 0.898147 | -0.003457 | 1/3 |
| round6 | zzr_scaffold_class_stratify | natural_heterogeneous/full | 3 | 0.900731 | -0.000873 | 2/3 |
| round6 | zzr_scaffold_class_random | natural_heterogeneous/full | 3 | 0.897613 | -0.003991 | 0/3 |
| round6 | scaffold_uniform | natural_heterogeneous/full | 3 | 0.901604 | +0.000000 | 0/3 |
| round6 | fedavg_u_uniform | natural_heterogeneous/full | 3 | 0.889707 | -0.011897 | 0/3 |
| round7 | zzr_scaffold_refresh_fast | natural_heterogeneous/full | 3 | 0.901710 | +0.000106 | 1/3 |
| round7 | zzr_fedavg_refresh_fast | natural_heterogeneous/full | 3 | 0.898526 | -0.003077 | 1/3 |
| round7 | zzr_scaffold_fast_0 | natural_heterogeneous/full | 3 | 0.876934 | -0.024670 | 0/3 |
| round7 | zzr_scaffold_fast_0.5 | natural_heterogeneous/full | 3 | 0.902203 | +0.000600 | 1/3 |
| round8 | zzr_scaffold_loss_rank_low | natural_heterogeneous/full | 3 | 0.886052 | -0.015551 | 0/3 |
| round8 | zzr_scaffold_loss_rank_high | natural_heterogeneous/full | 3 | 0.903102 | +0.001498 | 3/3 |
| round8 | zzr_scaffold_loss_rank_random | natural_heterogeneous/full | 3 | 0.898103 | -0.003501 | 0/3 |
| round9 | zzr_scaffold_loss_rank_high | natural_heterogeneous/full | 6 | 0.898033 | -0.002460 | 2/6 |
| round9 | scaffold_uniform | natural_heterogeneous/full | 6 | 0.900493 | +0.000000 | 0/6 |
| round10 | zzr_scaffold_full_loss_high | natural_heterogeneous/full | 3 | 0.890993 | -0.010611 | 0/3 |
| round10 | zzr_scaffold_full_loss_random | natural_heterogeneous/full | 3 | 0.896299 | -0.005305 | 1/3 |
| round11 | zzr_fedavg_loss_rank_high | natural_heterogeneous/full | 3 | 0.893352 | -0.008252 | 0/3 |
| round11 | zzr_fedavg_loss_rank_random | natural_heterogeneous/full | 3 | 0.896858 | -0.004745 | 1/3 |
| round11 | zzr_fedavg_full_loss_high | natural_heterogeneous/full | 3 | 0.898379 | -0.003225 | 1/3 |
| round11 | zzr_fedavg_full_loss_random | natural_heterogeneous/full | 3 | 0.893437 | -0.008167 | 0/3 |
| round12 | zzr_scaffold_geometry_recursive | natural_heterogeneous/full | 3 | 0.900176 | -0.001428 | 1/3 |
| round12 | zzr_scaffold_geometry_linear | natural_heterogeneous/full | 3 | 0.897763 | -0.003841 | 1/3 |
| round12 | zzr_scaffold_geometry_random | natural_heterogeneous/full | 3 | 0.896565 | -0.005039 | 1/3 |
| round13 | scaffold_uniform | natural_heterogeneous/full | 3 | 0.901604 | +0.000000 | 0/3 |
| round13 | fedavg_u_uniform | natural_heterogeneous/full | 3 | 0.889707 | -0.011897 | 0/3 |
| round13 | zzr_fedavg_update_recursive | natural_heterogeneous/full | 3 | 0.887145 | -0.014459 | 0/3 |
| round13 | zzr_fedavg_update_random | natural_heterogeneous/full | 3 | 0.898239 | -0.003365 | 1/3 |
| round13 | zzr_scaffold_update_recursive | natural_heterogeneous/full | 3 | 0.900079 | -0.001525 | 1/3 |
| round13 | zzr_scaffold_update_random | natural_heterogeneous/full | 3 | 0.900069 | -0.001535 | 1/3 |
| round14 | zzr_fedavg_direction_recursive | natural_heterogeneous/full | 3 | 0.898184 | -0.003420 | 0/3 |
| round14 | zzr_fedavg_direction_random | natural_heterogeneous/full | 3 | 0.898239 | -0.003365 | 1/3 |
| round14 | zzr_scaffold_direction_recursive | natural_heterogeneous/full | 3 | 0.900339 | -0.001265 | 1/3 |
| round14 | zzr_scaffold_direction_random | natural_heterogeneous/full | 3 | 0.900069 | -0.001535 | 1/3 |
| round15 | zzr_scaffold_loss_consistency | natural_heterogeneous/full | 3 | 0.900269 | -0.001334 | 2/3 |
| round15 | zzr_scaffold_history_mean | natural_heterogeneous/full | 3 | 0.900357 | -0.001246 | 1/3 |
| round15 | zzr_scaffold_history_rms | natural_heterogeneous/full | 3 | 0.903102 | +0.001498 | 3/3 |
| round15 | zzr_scaffold_history_none | natural_heterogeneous/full | 3 | 0.898103 | -0.003501 | 0/3 |
| round16 | zzr_scaffold_cohort_2 | natural_heterogeneous/full | 3 | 0.900511 | -0.001093 | 1/3 |
| round16 | zzr_scaffold_cohort_1 | natural_heterogeneous/full | 3 | 0.896484 | -0.005120 | 0/3 |
| round16 | zzr_fedavg_cohort_2 | natural_heterogeneous/full | 3 | 0.894551 | -0.007052 | 1/3 |
| round16 | zzr_fedavg_cohort_1 | natural_heterogeneous/full | 3 | 0.896811 | -0.004793 | 1/3 |
| round17 | zzr_scaffold_batched_cohort_2 | natural_heterogeneous/full | 3 | 0.895819 | -0.005785 | 1/3 |
| round17 | zzr_scaffold_batched_cohort_1 | natural_heterogeneous/full | 3 | 0.902646 | +0.001042 | 1/3 |
| round18 | zzr_scaffold_alignment_high | natural_heterogeneous/full | 3 | 0.898754 | -0.002849 | 1/3 |
| round18 | zzr_scaffold_alignment_low | natural_heterogeneous/full | 3 | 0.894794 | -0.006810 | 2/3 |
| round18 | zzr_scaffold_alignment_random | natural_heterogeneous/full | 3 | 0.899094 | -0.002510 | 1/3 |
| round19 | scaffold_uniform | natural_heterogeneous/full | 3 | 0.901604 | +0.000000 | 0/3 |
| round19 | fedavg_u_uniform | natural_heterogeneous/full | 3 | 0.889707 | -0.011897 | 0/3 |
| round19 | zzr_scaffold_memory_two | natural_heterogeneous/full | 3 | 0.899076 | -0.002527 | 1/3 |
| round19 | zzr_scaffold_memory_last | natural_heterogeneous/full | 3 | 0.891922 | -0.009682 | 0/3 |
| round19 | zzr_scaffold_memory_random | natural_heterogeneous/full | 3 | 0.900875 | -0.000729 | 1/3 |
| round20 | scaffold_uniform | natural_heterogeneous/full | 3 | 0.901604 | +0.000000 | 0/3 |
| round20 | fedavg_u_uniform | natural_heterogeneous/full | 3 | 0.889707 | -0.011897 | 0/3 |
| round20 | zzr_scaffold_gradient_moments_high | natural_heterogeneous/full | 3 | 0.892594 | -0.009010 | 0/3 |
| round20 | zzr_scaffold_gradient_moments_low | natural_heterogeneous/full | 3 | 0.867270 | -0.034334 | 0/3 |
| round20 | zzr_scaffold_gradient_moments_random | natural_heterogeneous/full | 3 | 0.902972 | +0.001368 | 1/3 |
| round21 | zzr_scaffold_pure_tier_speed | natural_heterogeneous/full | 3 | 0.901244 | -0.000360 | 1/3 |
| round21 | zzr_scaffold_pure_tier_random | natural_heterogeneous/full | 3 | 0.902938 | +0.001334 | 2/3 |
| round21 | zzr_fedavg_pure_tier_speed | natural_heterogeneous/full | 3 | 0.897695 | -0.003908 | 1/3 |
| round21 | zzr_fedavg_pure_tier_random | natural_heterogeneous/full | 3 | 0.889294 | -0.012310 | 0/3 |
| round22 | zzr_scaffold_tier_balance_g1_c1 | natural_heterogeneous/full | 3 | 0.898508 | -0.003096 | 2/3 |
| round22 | zzr_scaffold_tier_balance_g1_c0 | natural_heterogeneous/full | 3 | 0.899890 | -0.001713 | 1/3 |
| round22 | zzr_scaffold_tier_balance_g0_c1 | natural_heterogeneous/full | 3 | 0.900209 | -0.001395 | 1/3 |
| round22 | zzr_scaffold_tier_balance_g0_c0 | natural_heterogeneous/full | 3 | 0.900423 | -0.001180 | 0/3 |
| round23 | zzr_scaffold_size_choice_low | natural_heterogeneous/full | 3 | 0.895327 | -0.006277 | 0/3 |
| round23 | zzr_scaffold_size_choice_high | natural_heterogeneous/full | 3 | 0.901372 | -0.000232 | 1/3 |
| round23 | zzr_scaffold_size_choice_random | natural_heterogeneous/full | 3 | 0.897784 | -0.003820 | 0/3 |
| round24 | zzr_scaffold_pair_antithetic | natural_heterogeneous/full | 3 | 0.896205 | -0.005399 | 0/3 |
| round24 | zzr_scaffold_pair_random_pairs | natural_heterogeneous/full | 3 | 0.900772 | -0.000832 | 1/3 |
| round24 | zzr_scaffold_pair_recursive | natural_heterogeneous/full | 3 | 0.898666 | -0.002938 | 1/3 |
| round25 | scaffold_uniform | natural_heterogeneous/full | 3 | 0.901604 | +0.000000 | 0/3 |
| round25 | fedavg_u_uniform | natural_heterogeneous/full | 3 | 0.889707 | -0.011897 | 0/3 |
| round25 | zzr_scaffold_forecast_antithetic | natural_heterogeneous/full | 3 | 0.899647 | -0.001957 | 1/3 |
| round25 | zzr_scaffold_forecast_random_pairs | natural_heterogeneous/full | 3 | 0.898741 | -0.002862 | 0/3 |
| round25 | zzr_scaffold_forecast_recursive | natural_heterogeneous/full | 3 | 0.897161 | -0.004443 | 0/3 |
| round26 | zzr_scaffold_forecast_partition_joint | natural_heterogeneous/full | 3 | 0.900762 | -0.000841 | 1/3 |
| round26 | zzr_scaffold_forecast_partition_variance_only | natural_heterogeneous/full | 3 | 0.902609 | +0.001005 | 2/3 |
| round26 | zzr_scaffold_forecast_partition_speed_only | natural_heterogeneous/full | 3 | 0.903706 | +0.002103 | 1/3 |
| round26 | zzr_scaffold_forecast_partition_random | natural_heterogeneous/full | 3 | 0.896184 | -0.005420 | 1/3 |
| round27 | scaffold_uniform | natural_heterogeneous/full | 3 | 0.901604 | +0.000000 | 0/3 |
| round27 | fedavg_u_uniform | natural_heterogeneous/full | 3 | 0.889707 | -0.011897 | 0/3 |
| round27 | zzr_scaffold_forecast_partition_joint | natural_heterogeneous/full | 3 | 0.900762 | -0.000841 | 1/3 |
| round27 | zzr_scaffold_phased_forecast_joint | natural_heterogeneous/full | 3 | 0.896506 | -0.005098 | 1/3 |
| round27 | zzr_scaffold_phased_forecast_random | natural_heterogeneous/full | 3 | 0.894809 | -0.006795 | 0/3 |
| round28 | zzr_scaffold_block_forecast_joint_without | natural_heterogeneous/full | 3 | 0.900253 | -0.001351 | 2/3 |
| round28 | zzr_scaffold_block_forecast_joint_with | natural_heterogeneous/full | 3 | 0.904246 | +0.002643 | 3/3 |
| round28 | zzr_scaffold_block_forecast_random_without | natural_heterogeneous/full | 3 | 0.901212 | -0.000392 | 1/3 |
| round28 | zzr_scaffold_block_forecast_random_with | natural_heterogeneous/full | 3 | 0.895990 | -0.005613 | 0/3 |
| round29 | scaffold_uniform | natural_heterogeneous/full | 3 | 0.901604 | +0.000000 | 0/3 |
| round29 | fedavg_u_uniform | natural_heterogeneous/full | 3 | 0.889707 | -0.011897 | 0/3 |
| round29 | zzr_scaffold_control_residual_high | natural_heterogeneous/full | 3 | 0.900178 | -0.001426 | 1/3 |
| round29 | zzr_scaffold_control_residual_low | natural_heterogeneous/full | 3 | 0.888726 | -0.012878 | 0/3 |
| round29 | zzr_scaffold_control_residual_age | natural_heterogeneous/full | 3 | 0.901169 | -0.000434 | 1/3 |
| round29 | zzr_scaffold_control_residual_random | natural_heterogeneous/full | 3 | 0.899751 | -0.001853 | 1/3 |
| round30 | scaffold_uniform | natural_heterogeneous/full | 3 | 0.901604 | +0.000000 | 0/3 |
| round30 | zzr_scaffold_flipflop_reverse | natural_heterogeneous/full | 3 | 0.899282 | -0.002322 | 1/3 |
| round30 | zzr_scaffold_flipflop_repeat | natural_heterogeneous/full | 3 | 0.900014 | -0.001590 | 1/3 |
| round30 | zzr_scaffold_flipflop_fresh | natural_heterogeneous/full | 3 | 0.893000 | -0.008603 | 1/3 |
| round31 | scaffold_uniform | natural_heterogeneous/full | 3 | 0.901604 | +0.000000 | 0/3 |
| round31 | zzr_scaffold_compact_forecast_joint | natural_heterogeneous/full | 3 | 0.901404 | -0.000200 | 1/3 |
| round31 | zzr_scaffold_compact_forecast_random | natural_heterogeneous/full | 3 | 0.899303 | -0.002301 | 0/3 |
| round31 | zzr_scaffold_compact_forecast_joint_original_fee | natural_heterogeneous/full | 3 | 0.900762 | -0.000841 | 1/3 |

## 证据与复现

- 每轮假设、改动、设置、结论和下一步依据：[CONTINUATION.md](CONTINUATION.md)。最初三轮：[RESULTS.md](RESULTS.md)。
- 不可变记录runs/保留种子/配置哈希/代码提交/协议/成本/工件SHA。实际日志、模型和配置在每条record的本地artifact_uri中。
- 在对应源提交执行 `uv run --locked --exact python agents/zzr/run_study.py agents/zzr/configs/roundN.json`。旧ID不会重写；新复跑使用reporting/prepare_replay.py生成新ID并先提交。
- 汇总：`uv run --locked --exact python agents/zzr/reporting/continuation_summary.py CAMPAIGN...`；完整记录审计：`uv run --locked --exact python agents/zzr/reporting/audit_continuation.py`。
- 不自动push、合并或晋级Champion。用户未提交课程要求文档完整保留。新独立评估尚未设计/登记/运行；旧确认与测试成绩不进入此研究。

本报告可由 `uv run --locked --exact python agents/zzr/reporting/progress_report.py` 重建。
