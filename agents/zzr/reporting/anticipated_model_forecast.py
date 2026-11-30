"""Anticipate the next selected model with the already received server control.

The horizon is N/k=5, the expected inter-participation interval under uniform
marginals in stationarity. It is not a tuned age, phase or validation rule.
This heuristic freezes the control direction across the interval; it can fail.
"""
import json,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json,file_hash
from flbench.research import write_json


def main():
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    import torch
    from benchmark.data import load_prepared
    from benchmark.model import build_model
    from benchmark.trainer import train_local
    output=ROOT/'agents/zzr/evidence/anticipated-model-forecast.json'
    rawout=ROOT/'artifacts/zzr-diagnostics/anticipated-model-forecast-v1.npz'
    if output.exists() or rawout.exists():raise FileExistsError('Retain original evidence')
    source=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    script=Path(__file__).relative_to(ROOT).as_posix()
    assert subprocess.check_output(['git','show',source+':'+script],cwd=ROOT)==Path(__file__).read_bytes()
    evidence=[load_json(ROOT/'agents/zzr/evidence'/name) for name in ('forecast-drift-components.json','covariance-path-diagnosis.json')]
    for e in evidence:assert file_hash(ROOT/e['raw_artifact_uri'])==e['raw_artifact_sha256']
    prior,states=[np.load(ROOT/e['raw_artifact_uri'],allow_pickle=False) for e in evidence]
    cfg=load_json(ROOT/'configs/benchmark/hapt_v1.json');data=load_prepared(ROOT,scenario='natural_heterogeneous',evaluation_stage='development')
    ids=sorted(data.train);model=build_model(cfg);template=model.state_dict()
    horizon=len(ids)/cfg['training']['clients_per_round'];scale=cfg['training']['local_steps']*cfg['training']['initial_learning_rate']
    assert horizon==5 and scale==.4
    def unflat(v):
        state={};offset=0
        for k,t in template.items():
            state[k]=torch.from_numpy(v[offset:offset+t.numel()].reshape(t.shape).astype(np.float32).copy());offset+=t.numel()
        assert offset==len(v);return state
    def flat(s):return torch.cat([v.detach().reshape(-1) for v in s.values()]).double().numpy()
    rows=[];arrays={};probes=0;start,cpu=time.perf_counter(),time.process_time()
    for seed in (11,22,33):
        for rnd in (25,50,75,100):
            current=unflat(states[f'model_{seed}_{rnd}']);server=unflat(states[f'server_{seed}_{rnd}'])
            predicted=[];old_errors=[];new_errors=[]
            for j,client in enumerate(ids):
                old=unflat(prior[f'old_model_{seed}_{rnd}'][j]);old_server=unflat(prior[f'old_server_{seed}_{rnd}'][j]);control=unflat(states[f'controls_{seed}_{rnd}'][j])
                expected={k:old[k]-horizon*scale*old_server[k] for k in old}
                old_errors.append(float(np.square(flat(old)-flat(current)).sum()))
                new_errors.append(float(np.square(flat(expected)-flat(current)).sum()))
                for fresh in (False,True):
                    initial=current if fresh else expected;sc=server if fresh else old_server
                    model.load_state_dict(initial);g=torch.Generator();g.set_state(torch.from_numpy(prior[f'private_rng_{seed}_{rnd}'][j].copy()))
                    report=train_local(model,data.train[client],g,cfg,server_control=sc,client_control=control);assert report['steps']==4;probes+=1
                    update=flat(initial)-flat(model.state_dict())
                    if fresh:np.testing.assert_array_equal(update,prior[f'fresh_{seed}_{rnd}'][j])
                    else:predicted.append(update+scale*(flat(server)-flat(old_server)))
            predicted=np.stack(predicted);target=prior[f'fresh_{seed}_{rnd}'];target=target-target.mean(0)
            zero=float(np.square(target).sum(1).mean());metrics={}
            for name,p in [('anticipated',predicted),('stale',prior[f'stale_{seed}_{rnd}'])]:
                error=p-p.mean(0)-target;mse=float(np.square(error).sum(1).mean())
                metrics[name]={'centered_mse':mse,'mse_to_zero':mse/zero}
            ratio=metrics['anticipated']['centered_mse']/metrics['stale']['centered_mse']
            rows.append({'seed':seed,'round':rnd,'zero_mse':zero,'metrics':metrics,'anticipated_to_stale_mse':ratio,
                         'anticipated_to_stale_model_position_mse':sum(new_errors)/sum(old_errors)})
            arrays[f'anticipated_{seed}_{rnd}']=predicted;arrays[f'old_model_error_{seed}_{rnd}']=np.array(old_errors);arrays[f'anticipated_model_error_{seed}_{rnd}']=np.array(new_errors)
            print(json.dumps({'seed':seed,'round':rnd,'mse_zero':metrics['anticipated']['mse_to_zero'],'mse_stale':ratio,'position_mse_ratio':sum(new_errors)/sum(old_errors)}),flush=True)
    summary=[]
    for seed in (11,22,33):
        group=[r for r in rows if r['seed']==seed];total={m:sum(r['metrics'][m]['centered_mse'] for r in group) for m in ('anticipated','stale')}
        summary.append({'seed':seed,'anticipated_mse_to_zero':total['anticipated']/sum(r['zero_mse'] for r in group),'anticipated_to_stale':total['anticipated']/total['stale']})
    passed=all(r['anticipated_mse_to_zero']<=.5 and r['anticipated_to_stale']<=.8 for r in summary)
    passed &= sum(r['anticipated_to_stale_mse']<1 for r in rows)>=9 and all(r['metrics']['anticipated']['mse_to_zero']<1 for r in rows)
    np.savez_compressed(rawout,**arrays)
    write_json(output,{'pass':bool(passed),'source_commit':source,'rows':rows,'summary':summary,
                       'raw_artifact_uri':rawout.relative_to(ROOT).as_posix(),'raw_artifact_sha256':file_hash(rawout),
                       'inputs':[{'uri':e['raw_artifact_uri'],'sha256':e['raw_artifact_sha256']} for e in evidence],
                       'horizon_N_over_k':horizon,'anticipated_global_displacement_scale':horizon*scale,
                       'additional_real_minibatch_shadow_calls':probes,'additional_shadow_sgd_steps':probes*4,'fresh_exact_cross_artifact_checks':360,
                       'new_independent_performance_runs':0,'new_validation_forwards':0,'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu,
                       'gate':'All3 pooled centered full3526 anticipated MSE<=.5 zero and<=.8 stale;>=9/12 points improve stale and all12 MSE/zero<1. Fixed horizonN/k and original eta/K, no horizon/phase/damping search.',
                       'limitations':'Forecast available locally after selection uses old received model/server control, new local control, and cloned next private minibatches. It assumes future global drift approximately follows the old server control; N/k is a participation-scale heuristic, not the known next arrival. Fresh oracle only checks cross-artifact identity. Auxiliary full-network SGD and real telemetry require measured fees; prior58-unit exploratory full-shadow cost is not lowered or counted as paid head19. No real model/data/SGD changes and no Macro-F1 claim.'})
    print(json.dumps({'pass':bool(passed),'summary':summary}),flush=True)


if __name__=='__main__':main()
