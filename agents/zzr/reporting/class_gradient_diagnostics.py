"""Audit v3/v4 bridges and observed representation/coverage mechanisms."""
import json,sys,statistics as st
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json,file_hash
from flbench.research import write_json

def state(record):
    import torch
    if record['stage']!='development':raise ValueError('Open development only')
    if file_hash(ROOT/record['artifact_uri'])!=record['artifact_sha256']:raise ValueError('Artifact checksum')
    return torch.load(ROOT/'artifacts'/record['run_id']/'checkpoint.pt',map_location='cpu',weights_only=True)

if __name__=='__main__':
    configure_cpu_runtime(ROOT,11)
    import torch
    records=[load_json(p) for p in (ROOT/'agents/zzr/runs').glob('*.json')]
    rows=[];bridges=[]
    for r in records:
        if not r['run_id'].startswith('zzr-r6-class-gradient-v1-'):continue
        s=state(r)
        if r['method_id'] in ('scaffold_uniform','fedavg_u_uniform'):
            old=[x for x in records if x['run_id'].startswith('zzr-r1-') and x['method_id']==r['method_id'] and x['seed']==r['seed']]
            if len(old)!=1:raise ValueError('Ambiguous bridge')
            prior=old[0];v=state(prior)
            flags={'metrics':r['j_dev']==prior['j_dev'],'rounds':r['completed_rounds']==prior['completed_rounds'],
                'budget':r['sim_seconds_used']==prior['sim_seconds_used'],
                'bytes':r['up_bytes']==prior['up_bytes'] and r['down_bytes']==prior['down_bytes'],
                'model':all(torch.equal(t,v['model'][k]) for k,t in s['model'].items()),'logs':s['logs']==v['logs']}
            bridges.append({'current':r['run_id'],'prior':prior['run_id'],'equal':flags})
            if not all(flags.values()):raise ValueError('Protocol bridge altered baseline!')
        else:
            p=s['policy'];summary=load_json(ROOT/'artifacts'/r['run_id']/'summary.json');counts=summary['participations']
            rows.append({'run_id':r['run_id'],'method':r['method_id'],'seed':r['seed'],
                'cached_gradient_mean_squared_matching_error':p['error_sum']/p['error_count'],
                'observed_selection_rounds':p['error_count'],'min_participations':min(counts.values()),
                'max_participations':max(counts.values()),'participation_cv':st.pstdev(counts.values())/st.mean(counts.values()),
                'rounds':r['completed_rounds'],'macro_f1':r['j_dev']})
    if len(bridges)!=6 or len(rows)!=9:raise ValueError('Wait for whole registered matrix')
    write_json(ROOT/'agents/zzr/evidence/class-gradient-mechanism-v1.json',{'protocol_bridges':bridges,'rows':rows})
    print(json.dumps({'bridge_count':len(bridges),'all_equal':True,'rows':rows},indent=2))
