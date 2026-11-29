"""Require exact baseline model/trajectory/accounting across interface versions."""
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.repository import load_json,file_hash
from flbench.research import write_json
from flbench.environment import configure_cpu_runtime

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('new_campaign');parser.add_argument('prior_campaign');parser.add_argument('--output',required=True)
    parser.add_argument('--methods',nargs='+',default=['scaffold_uniform','fedavg_u_uniform']);parser.add_argument('--expected',type=int,default=6);args=parser.parse_args()
    configure_cpu_runtime(ROOT,11)
    import torch
    def records(prefix):
        result={}
        for p in (ROOT/'agents/zzr/runs').glob('zzr-'+prefix+'-*.json'):
            r=load_json(p)
            if r['stage']!='development':raise ValueError('Development only')
            if r['method_id'] in args.methods:
                assert r['status']=='complete';result[(r['method_id'],r['scenario'],r['seed'])]=r
        return result
    before,after=records(args.prior_campaign),records(args.new_campaign)
    def exact(a,b):
        if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
        if isinstance(a,dict):return isinstance(b,dict) and set(a)==set(b) and all(exact(a[k],b[k]) for k in a)
        if isinstance(a,(list,tuple)):return type(a)==type(b) and len(a)==len(b) and all(exact(x,y) for x,y in zip(a,b))
        return a==b
    checks=[]
    for key,a in after.items():
        b=before[key]
        for r in (a,b):assert file_hash(ROOT/r['artifact_uri'])==r['artifact_sha256']
        sa=torch.load(ROOT/'artifacts'/a['run_id']/'checkpoint.pt',weights_only=True,map_location='cpu')
        sb=torch.load(ROOT/'artifacts'/b['run_id']/'checkpoint.pt',weights_only=True,map_location='cpu')
        fields=('data_hash','cost_hash','budget_sim_seconds','j_dev','completed_rounds','sim_seconds_used','up_bytes','down_bytes')
        equal={f:a[f]==b[f] for f in fields}
        equal['model']=all(torch.equal(v,sb['model'][k]) for k,v in sa['model'].items())
        equal['logs']=sa['logs']==sb['logs']
        for field in ('client_rng','server_control','client_controls','curve','policy'):
            equal[field]=exact(sa[field],sb[field])
        assert all(equal.values()) and a['protocol_hash']!=b['protocol_hash']
        checks.append({'new':a['run_id'],'prior':b['run_id'],'equal':equal})
    assert len(checks)==args.expected,'Wait for all expected complete bridge runs'
    write_json(ROOT/'agents/zzr/evidence'/args.output,{'all_equal':True,'checks':checks})
    print(len(checks),'protocol bridge pairs: exact metrics, logs, models, controls, policy, RNG and accounting')
