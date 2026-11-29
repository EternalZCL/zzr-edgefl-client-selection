"""Describe paid control variability without additional client probes."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json
from flbench.research import write_json

if __name__=='__main__':
    configure_cpu_runtime(ROOT,11)
    import torch,numpy as np
    rows=[]
    for seed in (11,22,33):
        r=next(load_json(p) for p in (ROOT/'agents/zzr/runs').glob('zzr-r6-*.json') if load_json(p)['method_id']=='scaffold_uniform' and load_json(p)['seed']==seed)
        s=torch.load(ROOT/'artifacts'/r['run_id']/'checkpoint.pt',map_location='cpu',weights_only=True)
        for name,keys in (('bias6',['2.bias']),('head390',['2.weight','2.bias']),('full3526',list(s['model']))):
            a=np.stack([np.concatenate([v[k].numpy().ravel() for k in keys]) for v in s['client_controls'].values()]);a=a-a.mean(0)
            var=np.linalg.svd(a.astype(float),compute_uv=False)**2;var=var/var.sum()
            rows.append({'seed':seed,'representation':name,'dimensions':a.shape[1],'pca_variance_fractions':var.tolist(),'first_component':float(var[0]),'first_six':float(var[:6].sum())})
    write_json(ROOT/'agents/zzr/evidence/control-spectrum.json',{'scope':'offline_paid_historical_controls_not_free_online_feedback','rows':rows})
    print([{k:v for k,v in r.items() if k!='pca_variance_fractions'} for r in rows])
