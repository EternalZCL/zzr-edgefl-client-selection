"""Rebuild a current, protocol-separated index of every zzr campaign."""
import statistics as st,sys
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.repository import load_json

if __name__=='__main__':
    records=[load_json(p) for p in (ROOT/'agents/zzr/runs').glob('*.json')]
    if any(r['stage']!='development' for r in records):raise ValueError('No reserved evaluation allowed')
    def pair_key(r):return tuple(r[k] for k in ('protocol_hash','data_hash','cost_hash','scenario','seed','budget_sim_seconds'))
    baselines={}
    for r in records:
        if r['method_id']=='scaffold_uniform' and r['fidelity']=='full' and r['status']=='complete':
            key=pair_key(r)
            if key in baselines:assert baselines[key]['j_dev']==r['j_dev']
            baselines[key]=r
    by_id={r['run_id']:r for r in records}
    lines=['# zzr 持续开发研究进展','',
       '目标仍为相同B下客户端等权Macro-F1稳定提高。尚无策略通过CONTINUATION.md预登记的新16开发种子稳定性检查；所有数字仅来自训练/开放验证。',
       '',f'当前已登记终态{len(records)}条，complete={sum(r["status"]=="complete" for r in records)}，其他={sum(r["status"]!="complete" for r in records)}；包括最初三轮60条。ghj原372条全部属于继承成果，不计个人新增。',
       '', '相对差均为同协议/成本/数据/场景/B/种子的canonical SCAFFOLD配对；不同协议不混榜。旧三种子的重复运行不是新增独立样本；同一开放数据上的种子复验不是新数据确认。',
       '', '| 轮次 | 完成/登记 | 源提交 |', '| --- | ---: | --- |']
    paths=sorted((ROOT/'agents/zzr/configs').glob('round*.json'),key=lambda p:int(p.stem[5:]))
    groups=[]
    for p in paths:
        spec=load_json(p);rows=[by_id.get(f"zzr-{spec['campaign_id']}-{i:03d}") for i in range(1,len(spec['runs'])+1)]
        existing=[r for r in rows if r is not None];commits=sorted({r['git_commit'][:7] for r in existing})
        lines.append(f'| {p.stem} | {sum(r is not None and r["status"]=="complete" for r in rows)}/{len(rows)} | {", ".join(commits) or "尚未运行"} |')
        grouped=defaultdict(list)
        for r in existing:
            if r['status']=='complete':grouped[(r['method_id'],r['config_hash'],r['scenario'],r['fidelity'])].append(r)
        for key,rs in grouped.items():groups.append((p.stem,key,rs))
    lines+=['','## 全部配置的已完成结果','','缺失配对用“—”，不补零；partial行不是完整预算性能结论。',
       '', '| 轮次 | 方法 | 场景/保真度 | n | Macro-F1 | 配对差 | 正差数 |', '| --- | --- | --- | ---: | ---: | ---: | ---: |']
    for rnd,key,rs in groups:
        ds=[r['j_dev']-baselines[pair_key(r)]['j_dev'] for r in rs if pair_key(r) in baselines and r['fidelity']=='full']
        delta=f'{st.mean(ds):+.6f}' if len(ds)==len(rs) else '—';wins=f'{sum(d>0 for d in ds)}/{len(ds)}' if ds else '—'
        lines.append(f'| {rnd} | {key[0]} | {key[2]}/{key[3]} | {len(rs)} | {st.mean(r["j_dev"] for r in rs):.6f} | {delta} | {wins} |')
    lines+=['','## 证据与复现','',
      '- 每轮假设、改动、设置、结论和下一步依据：[CONTINUATION.md](CONTINUATION.md)。最初三轮：[RESULTS.md](RESULTS.md)。',
      '- 不可变记录runs/保留种子/配置哈希/代码提交/协议/成本/工件SHA。实际日志、模型和配置在每条record的本地artifact_uri中。',
      '- 在对应源提交执行 `uv run --locked --exact python agents/zzr/run_study.py agents/zzr/configs/roundN.json`。旧ID不会重写；新复跑使用reporting/prepare_replay.py生成新ID并先提交。',
      '- 汇总：`uv run --locked --exact python agents/zzr/reporting/continuation_summary.py CAMPAIGN...`；完整记录审计：`uv run --locked --exact python agents/zzr/reporting/audit_continuation.py`。',
      '- 不自动push、合并或晋级Champion。用户未提交课程要求文档完整保留。新独立评估尚未设计/登记/运行；旧确认与测试成绩不进入此研究。',
      '', '本报告可由 `uv run --locked --exact python agents/zzr/reporting/progress_report.py` 重建。']
    (ROOT/'agents/zzr/CONTINUATION_RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')
    print('Current report:',len(records),'terminal records;',len(groups),'configuration groups')
