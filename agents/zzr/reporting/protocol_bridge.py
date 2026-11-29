"""Require exact baseline model/trajectory/accounting across interface versions."""
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.repository import load_json,file_hash
from flbench.research import write_json
from flbench.environment import configure_cpu_runtime

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('new_campaign');parser.add_argument('prior_campaign');parser.add_argument('--output',required=True);args=parser.parse_args()
    configure_cpu_runtime(ROOT,11)
    import torch
    def records(prefix):
        result={}
        for p in (ROOT/'agents/zzr/runs').glob('zzr-'+prefix+'-*.json'):
            r=load_json(p)
            if r['stage']!='development':raise ValueError('Development only')
            if r['method_id'] in ('scaffold_uniform','fedavg_u_uniform'):
                assert r['status']=='complete';result[(r['method_id'],r['scenario'],r['seed'])]=r
        return result
    before,after=records(args.prior_campaign),records(args.new_campaign)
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
        assert all(equal.values()) and a['protocol_hash']!=b['protocol_hash']
        checks.append({'new':a['run_id'],'prior':b['run_id'],'equal':equal})
    assert len(checks)==6,'Wait for six complete canonical bridge runs'
    write_json(ROOT/'agents/zzr/evidence'/args.output,{'all_equal':True,'checks':checks})
    print('Six protocol bridge pairs: exact metrics, logs, models and accounting')
