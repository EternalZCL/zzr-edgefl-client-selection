"""Offline Monte Carlo of existing four-step local updates at frozen models.

No validation evaluation, policy information, full-budget performance runs or
new data seeds. All 8 repeats start from exactly the same global/control state.
"""
import json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json,file_hash
from flbench.research import write_json


def components(samples):
    import numpy as np
    n,repeats,_=samples.shape;k=6
    a=samples.astype(np.float64);means=a.mean(1)
    within_each=np.square(a-means[:,None]).sum((1,2))/(repeats-1)
    within=float(within_each.mean())
    between_observed=float(np.square(means-means.mean(0)).sum(1).mean())
    # Sample client means include MC noise. Correct the *population* variance
    # across N means by (N-1)/N times average variance / repeats.
    between=between_observed-(n-1)/n*within/repeats
    selection=(n-k)/(k*(n-1))*between
    minibatch=within/k;total=selection+minibatch
    return {'mean_within_client_update_variance':within,'observed_between_client_mean_variance':between_observed,
        'mc_noise_corrected_between_client_variance':between,
        'uniform_cohort_between_component':selection,'uniform_cohort_within_component':minibatch,
        'estimated_between_fraction':selection/total if between>=0 and total>0 else None,
        'within_client_variance_min':float(within_each.min()),'within_client_variance_max':float(within_each.max()),
        'within_client_variance_cv':float(within_each.std()/within),
        'within_client_variances':within_each.tolist()}


if __name__=='__main__':
    raw=ROOT/'artifacts/zzr-diagnostics/update-variance-v1.npz'
    if raw.exists():raise FileExistsError('Retain previous diagnostic samples')
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    import torch
    from benchmark.data import load_prepared
    from benchmark.model import build_model
    from benchmark.trainer import train_local
    cfg=load_json(ROOT/'configs/benchmark/hapt_v1.json');assert cfg['training']['local_steps']==4
    repeats=8;arrays={};results=[];started=time.perf_counter();cpu=time.process_time();calls=0
    for index,seed in enumerate((11,22,33),1):
        cp=ROOT/'artifacts'/f'zzr-r20-gradient-moments-v1-{index:03d}'/'checkpoint.pt';before=file_hash(cp)
        state=torch.load(cp,weights_only=True,map_location='cpu');data=load_prepared(ROOT,scenario='natural_heterogeneous',seed=seed)
        ids=sorted(data.train);model=build_model(cfg);keys=list(state['model'])
        offsets={};offset=0
        for key in keys:offsets[key]=list(range(offset,offset+state['model'][key].numel()));offset+=state['model'][key].numel()
        full=np.arange(offset);head=np.array(offsets['2.weight']+offsets['2.bias']);bias=np.array(offsets['2.bias'])
        for mode in ('scaffold','fedavg'):
            draws=[]
            for c in ids:
                client_draws=[]
                for replicate in range(repeats):
                    model.load_state_dict(state['model'])
                    generator=torch.Generator().manual_seed(seed*100000+c*100+replicate)
                    kwargs={'server_control':state['server_control'],'client_control':state['client_controls'][c]} if mode=='scaffold' else {}
                    report=train_local(model,data.train[c],generator,cfg,**kwargs);assert report['steps']==4;calls+=1
                    local=model.state_dict();client_draws.append(torch.cat([(state['model'][k]-local[k]).reshape(-1) for k in keys]).numpy())
                draws.append(np.stack(client_draws))
            samples=np.stack(draws);assert samples.shape==(30,8,3526)
            arrays[f'{mode}_{seed}']=samples
            metrics={name:components(samples[:,:,ix]) for name,ix in [('full3526',full),('head390',head),('bias6',bias)]}
            results.append({'seed':seed,'mode':mode,'client_ids':ids,'checkpoint_sha256':before,'metrics':metrics})
            print(json.dumps({'seed':seed,'mode':mode,'between_fraction':{k:v['estimated_between_fraction'] for k,v in metrics.items()} }),flush=True)
        assert file_hash(cp)==before
    raw.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(raw,**arrays)
    out={'kind':'offline_fixed_state_four_step_update_variance','source_commit':__import__('subprocess').check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'raw_artifact_uri':raw.relative_to(ROOT).as_posix(),'raw_artifact_sha256':file_hash(raw),'local_training_calls':calls,'local_sgd_steps':calls*4,
        'repeats_per_client':repeats,'wall_seconds':time.perf_counter()-started,'cpu_seconds':time.process_time()-cpu,
        'formal_performance_runs_added':0,'new_independent_development_seeds_added':0,
        'limitations':'Only three canonical terminal models; eight local Monte Carlo repeats per client. This estimates conditional one-round update variance, not a global convergence/performance bound. FedAvg uses the same SCAFFOLD-trained fixed model for optimizer isolation, not a FedAvg performance endpoint. All additional probe work is offline, cannot be treated as free online policy information. Negative noise-corrected between estimates retained and corresponding fractions null.',
        'rows':results}
    write_json(ROOT/'agents/zzr/evidence/update-variance-budget.json',out)
    print(json.dumps({k:v for k,v in out.items() if k!='rows'},indent=2))
