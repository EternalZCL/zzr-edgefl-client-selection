"""Describe all frozen budget checkpoints; no new evaluation or best checkpoint."""
import json,statistics as st,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.repository import load_json,file_hash
from flbench.research import write_json

if __name__=='__main__':
    records=[]
    for campaign in ('r25-head-forecast-v1','r26-forecast-partition-v1'):
        records.extend(load_json(p) for p in sorted((ROOT/'agents/zzr/runs').glob('zzr-'+campaign+'-*.json')))
    assert len(records)==27 and all(r['status']=='complete' and r['stage']=='development' for r in records)
    baselines={r['seed']:r for r in records if r['method_id']=='scaffold_uniform'}
    rows=[]
    for r in records:
        if r['method_id']=='fedavg_u_uniform':continue
        assert file_hash(ROOT/r['artifact_uri'])==r['artifact_sha256']
        s=load_json(ROOT/'artifacts'/r['run_id']/'summary.json');b=load_json(ROOT/'artifacts'/baselines[r['seed']]['run_id']/'summary.json')
        curve=[]
        for x,y in zip(s['curve'],b['curve']):
            assert x['budget_fraction']==y['budget_fraction']
            curve.append({'budget_fraction':x['budget_fraction'],'rounds':x['completed_rounds'],
                'f1':x['metrics']['mean_client_macro_f1'],'delta':x['metrics']['mean_client_macro_f1']-y['metrics']['mean_client_macro_f1']})
        client_delta={str(x['client_id']):x['macro_f1']-next(y['macro_f1'] for y in b['per_client_metrics'] if y['client_id']==x['client_id']) for x in s['per_client_metrics']}
        rows.append({'run_id':r['run_id'],'method':r['method_id'],'seed':r['seed'],'curve':curve,
                     'last_quarter_f1_change':curve[-1]['f1']-curve[-2]['f1'],'final_per_client_delta':client_delta})
    groups=[]
    for method in sorted({r['method'] for r in rows}):
        chosen=[r for r in rows if r['method']==method]
        groups.append({'method':method,'budget_fraction':[.25,.5,.75,1.],
            'mean_f1':[st.mean(r['curve'][i]['f1'] for r in chosen) for i in range(4)],
            'mean_delta':[st.mean(r['curve'][i]['delta'] for r in chosen) for i in range(4)],
            'mean_rounds':[st.mean(r['curve'][i]['rounds'] for r in chosen) for i in range(4)],
            'last_quarter_changes':[r['last_quarter_f1_change'] for r in chosen],
            'final_improved_client_counts':[sum(d>0 for d in r['final_per_client_delta'].values()) for r in chosen]})
    write_json(ROOT/'agents/zzr/evidence/forecast-curve-review.json',{'groups':groups,'rows':rows,
        'new_evaluations':0,'limitations':'Descriptive review of all existing quarter-budget evaluations, not equal-round causal identification. Last full B remains the sole primary metric. Client identities are reporting only and never policy inputs.'})
    print(json.dumps(groups,indent=2))
