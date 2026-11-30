"""Normalization must not change any matched random-control trajectory."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json,file_hash
from flbench.research import write_json

if __name__=='__main__':
    configure_cpu_runtime(ROOT,11)
    import torch
    old=[load_json(p) for p in (ROOT/'agents/zzr/runs').glob('zzr-r13-*.json')];checks=[]
    for path in (ROOT/'agents/zzr/runs').glob('zzr-r14-*.json'):
        r=load_json(path)
        if not r['method_id'].endswith('_random'):continue
        prior=next(x for x in old if x['method_id']==r['method_id'].replace('_direction_','_update_') and x['seed']==r['seed'])
        assert r['stage']==prior['stage']=='development'
        for x in (r,prior):assert file_hash(ROOT/x['artifact_uri'])==x['artifact_sha256']
        a=torch.load(ROOT/'artifacts'/r['run_id']/'checkpoint.pt',weights_only=True,map_location='cpu')
        b=torch.load(ROOT/'artifacts'/prior['run_id']/'checkpoint.pt',weights_only=True,map_location='cpu')
        assert a['logs']==b['logs'] and all(torch.equal(v,b['model'][k]) for k,v in a['model'].items())
        assert all(r[k]==prior[k] for k in ('j_dev','protocol_hash','cost_hash','data_hash','sim_seconds_used','up_bytes','down_bytes','completed_rounds'))
        checks.append({'direction':r['run_id'],'raw':prior['run_id'],'model_logs_accounting_metrics_equal':True})
    assert len(checks)==6
    write_json(ROOT/'agents/zzr/evidence/direction-random-equivalence.json',{'checks':checks,'count_as_new_independent_seeds':False})
    print('Six full-budget random-control pairs are exactly equal')
