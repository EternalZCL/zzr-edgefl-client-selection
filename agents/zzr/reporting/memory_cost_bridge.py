"""Explain the last-only control via exact common-prefix training evidence."""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.repository import load_json
from flbench.research import write_json


if __name__=='__main__':
    current=[load_json(p) for p in (ROOT/'agents/zzr/runs').glob('zzr-r19-memory-v1-*.json')]
    old=[load_json(p) for p in (ROOT/'agents/zzr/runs').glob('zzr-r8-loss-rank-v1-*.json')]
    checks=[]
    for a in current:
        if a['method_id']!='zzr_scaffold_memory_last':continue
        b=next(r for r in old if r['method_id']=='zzr_scaffold_loss_rank_high' and r['seed']==a['seed'])
        def logs(r):return [json.loads(x) for x in (ROOT/'artifacts'/r['run_id']/'rounds.jsonl').read_text().splitlines()]
        la,lb=logs(a),logs(b);assert len(lb)==len(la)+1
        fields=('selected_clients','mean_local_loss','training_steps','up_bytes','down_bytes','synchronization_wait_seconds')
        assert all(all(x[k]==y[k] for k in fields) for x,y in zip(la,lb))
        checks.append({'seed':a['seed'],'new':a['run_id'],'old':b['run_id'],'common_training_prefix_identical':True,
            'new_rounds':len(la),'old_rounds':len(lb),'new_score':a['j_dev'],'old_score':b['j_dev']})
    assert len(checks)==3
    write_json(ROOT/'agents/zzr/evidence/memory-cost-prefix-bridge.json',{'score_not_cost_monotonic':True,'checks':checks,
        'interpretation':'Additional real work costs one fewer complete round for each last-only control. Exact selection/loss/message prefixes show no hidden optimizer change. This is endpoint sensitivity, not authorization to lower costs or change final-model metric.'})
    print(checks)
