"""Check optimized auxiliary arithmetic against the preregistered Torch path."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json,file_hash
from flbench.research import write_json

if __name__=='__main__':
    configure_cpu_runtime(ROOT,11)
    import torch,numpy as np
    from benchmark.data import load_prepared
    from benchmark.model import build_model
    from benchmark.trainer import train_local,next_head_forecast
    from benchmark.simulator import scaffold_controls
    from agents.zzr.reporting.lookahead_path_diagnosis import forecast_head_path
    cfg=load_json(ROOT/'configs/benchmark/hapt_v1.json');data=load_prepared(ROOT,scenario='natural_heterogeneous');rows=[]
    for index,seed in enumerate((11,22,33),1):
        cp_path=ROOT/'artifacts'/f'zzr-r20-gradient-moments-v1-{index:03d}'/'checkpoint.pt';sha=file_hash(cp_path)
        cp=torch.load(cp_path,weights_only=True,map_location='cpu');model=build_model(cfg)
        for c in sorted(data.train):
            model.load_state_dict(cp['model']);generator=torch.Generator().manual_seed(seed*1000+c)
            train_local(model,data.train[c],generator,cfg,server_control=cp['server_control'],client_control=cp['client_controls'][c])
            current={k:v.detach().clone() for k,v in model.state_dict().items()};rng=generator.get_state().clone()
            updated,_=scaffold_controls(cp['model'],current,cp['server_control'],cp['client_controls'][c],4,.1)
            expected=forecast_head_path(cp['model'],data.train[c],generator,cfg,cp['server_control'],updated)
            actual=next_head_forecast(cp['model'],current,data.train[c],generator,cfg,cp['server_control'],cp['client_controls'][c]).double().numpy()
            difference=actual-expected
            np.testing.assert_allclose(actual,expected,atol=1e-6,rtol=1e-5)
            assert torch.equal(rng,generator.get_state())
            assert all(torch.equal(v,model.state_dict()[k]) for k,v in current.items())
            rows.append({'seed':seed,'client':c,'max_abs_error':float(np.abs(difference).max()),
                         'relative_l2_error':float(np.linalg.norm(difference)/max(np.linalg.norm(expected),1e-20))})
        assert sha==file_hash(cp_path)
    out={'kind':'auxiliary_kernel_numeric_equivalence','cases':len(rows),'pass':True,'atol':1e-6,'rtol':1e-5,
         'max_abs_error':max(r['max_abs_error'] for r in rows),'max_relative_l2_error':max(r['relative_l2_error'] for r in rows),
         'trainer_sha256':file_hash(ROOT/'benchmark/trainer.py'),'rows':rows,
         'limitations':'Float32 kernel rounding may differ; this validates the same four-head-step predictor within tolerance, not identical selection trajectories. Real learner and RNG are untouched.'}
    path=ROOT/'agents/zzr/evidence/forecast-kernel-equivalence.json'
    if path.exists():raise FileExistsError('Preserve prior kernel audit')
    write_json(path,out);print(json.dumps({k:v for k,v in out.items() if k not in {'rows','limitations'}},indent=2))
