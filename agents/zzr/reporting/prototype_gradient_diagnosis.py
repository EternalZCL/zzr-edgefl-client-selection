"""Current-model class centroids as a low recurring-cost gradient proxy.

Static288-dimensional class means were previously rejected as grouping geometry.
This separately tests their nonlinear gradient at the CURRENT global model.
Summaries are offline until a paid once-per-client interface is implemented.
"""
import json,math,random,statistics as st,subprocess,sys,time
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json,file_hash
from flbench.research import write_json

if __name__=='__main__':
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    import torch
    import benchmark.simulator as sim
    from benchmark.data import load_prepared
    from benchmark.accounting import measure_round_cost
    from baselines.uniform import UniformPolicy
    from agents.zzr.forecast_partition import partition
    output=ROOT/'agents/zzr/evidence/prototype-gradient-diagnosis.json';rawout=ROOT/'artifacts/zzr-diagnostics/prototype-gradient-v1.npz'
    if output.exists() or rawout.exists():raise FileExistsError('Preserve original diagnosis')
    e=load_json(ROOT/'agents/zzr/evidence/control-staleness-diagnosis.json');u=load_json(ROOT/'agents/zzr/evidence/risk-transfer-diagnosis.json')
    assert file_hash(ROOT/e['raw_artifact_uri'])==e['raw_artifact_sha256'] and file_hash(ROOT/u['raw_artifact_uri'])==u['raw_artifact_sha256']
    gradients=np.load(ROOT/e['raw_artifact_uri'],allow_pickle=False);updates=np.load(ROOT/u['raw_artifact_uri'],allow_pickle=False)
    cfg=load_json(ROOT/'configs/benchmark/hapt_v1.json');cost=load_json(ROOT/'configs/system/cost_model.json');q=cost['selector_seconds']['oort']
    data=load_prepared(ROOT,scenario='natural_heterogeneous',evaluation_stage='development');ids=sorted(data.train)
    centroids=torch.stack([torch.stack([data.train[c][0][data.train[c][1]==k].mean(0) for k in range(6)]) for c in ids])
    priors=torch.stack([torch.bincount(data.train[c][1],minlength=6).float()/len(data.train[c][1]) for c in ids])
    assert centroids.shape==(30,6,48) and torch.isfinite(centroids).all()
    original_train=sim.train_local;rows=[];arrays={'class_means':centroids.numpy(),'class_priors':priors.numpy()};bridges=[]
    examples=0;start,cpu=time.perf_counter(),time.process_time()
    def flat(state):return torch.cat([v.detach().reshape(-1) for v in state.values()]).double().numpy()
    def same(a,b):
        if isinstance(a,torch.Tensor):return torch.equal(a,b)
        if isinstance(a,dict):return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
        return a==b
    def proxy(state):
        global examples
        with torch.no_grad():
            h=torch.relu(torch.nn.functional.linear(centroids,state['0.weight'],state['0.bias']))
            residual=torch.softmax(torch.nn.functional.linear(h,state['2.weight'],state['2.bias']),2)-torch.eye(6)[None,:,:]
            weighted=residual*priors[:,:,None]
            g=torch.cat([torch.matmul(weighted.transpose(1,2),h).reshape(30,-1),weighted.sum(1)],1)
        examples+=180;return g.double().numpy()
    for index,seed in enumerate((11,22,33),1):
        folder=ROOT/'artifacts'/f'zzr-r27-phased-forecast-v1-{index:03d}';cp=folder/'checkpoint.pt';sha=file_hash(cp)
        old=torch.load(cp,weights_only=True,map_location='cpu');info=sim.client_metadata(cfg,data,seed);speeds=np.array([x.compute_time_multiplier for x in info])
        log=old['logs'][0];calls=0;checked=0
        def duration(speed,paid):
            c=dict(cost);c['server_round_seconds']+=cost['scaffold_server_extra_seconds']+(109*q if paid else cost['selector_seconds']['uniform'])
            c['reference_train_step_seconds']=cost['scaffold_train_step_seconds']
            return measure_round_cost(cfg,[SimpleNamespace(client_id=i,compute_time_multiplier=speed) for i in range(6)],
                {i:(log['down_bytes']//6,log['up_bytes']//6) for i in range(6)},c)['sim_seconds']
        baseline=0.;previous=0.
        for speed in (1,4,16):
            p=math.comb(int(sum(speeds<=speed)),6)/math.comb(30,6)
            baseline+=(p-previous)*duration(speed,False);previous=p
        slope=4*cost['scaffold_train_step_seconds'];intercept=duration(1,True)-slope
        def capture(model,dataset,generator,protocol,**kwargs):
            global calls,checked
            rnd=calls//6+1;wanted=rnd in (25,50,75,100)
            if wanted and calls%6==0:
                g=proxy(model.state_dict());true=gradients[f'current_gradient_{seed}_{rnd}'];control=gradients[f'control_{seed}_{rnd}']
                target=true-control;target-=target.mean(0)
                forecasts={'prototype':g-control,'control_only':-control}
                actual=updates[f'full_updates_{seed}_{rnd}'];centered=actual-actual.mean(0)
                uniform_variance=.8/6*float(np.square(centered).sum())/29
                zero_mse=float(np.square(target).sum());metrics={}
                order=list(range(30));random.Random(2026113000+seed*100+rnd).shuffle(order)
                for name,value in forecasts.items():
                    z=value-value.mean(0);mse=float(np.square(z-target).sum())
                    gs,stats=partition(z[order],speeds[order],intercept=intercept,slope=slope)
                    groups=[[order[int(i)] for i in group] for group in gs]
                    assert sorted(c for group in groups for c in group)==list(range(30))
                    variance=st.mean(float(np.square(centered[group].mean(0)).sum()) for group in groups)
                    seconds=st.mean(duration(float(speeds[group].max()),True) for group in groups)
                    metrics[name]={'current_corrected_gradient_centered_mse':mse,'mse_to_zero':mse/zero_mse,
                        'full_update_variance':variance,'round_seconds_at_provisional_fee':seconds,
                        'variance_times_seconds':variance*seconds,'variance_time_to_unpaid_uniform':variance*seconds/(uniform_variance*baseline)}
                    arrays[f'{name}_groups_{seed}_{rnd}']=np.array(groups)
                arrays[f'prototype_gradient_{seed}_{rnd}']=g
                rows.append({'seed':seed,'round':rnd,'zero_mse':zero_mse,'uniform_variance_time':uniform_variance*baseline,'metrics':metrics})
                print(json.dumps({'seed':seed,'round':rnd,'prototype_mse_to_zero':metrics['prototype']['mse_to_zero'],
                    'mse_to_control_only':metrics['prototype']['current_corrected_gradient_centered_mse']/metrics['control_only']['current_corrected_gradient_centered_mse'],
                    'variance_time_ratio':metrics['prototype']['variance_time_to_unpaid_uniform']}),flush=True)
            before={k:v.detach().clone() for k,v in model.state_dict().items()} if wanted else None
            answer=original_train(model,dataset,generator,protocol,**kwargs)
            if wanted:
                client=next(c for c,(x,y) in data.train.items() if x.data_ptr()==dataset[0].data_ptr())
                np.testing.assert_array_equal(flat(before)-flat(model.state_dict()),updates[f'full_updates_{seed}_{rnd}'][ids.index(client)]);checked+=1
            calls+=1;return answer
        sim.train_local=capture
        try:result=sim.run_experiment(ROOT,cfg,data,UniformPolicy(seed),cost,seed=seed,scaffold=True,max_rounds=None,budget_seconds=cfg['evaluation']['budget_sim_seconds'],capture_curve=True)
        finally:sim.train_local=original_train
        for key in ('model','logs','curve','server_control','client_controls','client_rng','policy'):assert same(result['state'][key],old[key]),key
        assert file_hash(cp)==sha and checked==24 and result['summary']['mean_client_macro_f1']==load_json(folder/'summary.json')['mean_client_macro_f1']
        bridges.append({'seed':seed,'checkpoint_sha256':sha,'all_state_bridge':True,'actual_full_update_checks':checked})
    summary=[]
    for seed in (11,22,33):
        group=[r for r in rows if r['seed']==seed]
        sums={name:sum(r['metrics'][name]['current_corrected_gradient_centered_mse'] for r in group) for name in ('prototype','control_only')}
        summary.append({'seed':seed,'prototype_mse_to_zero':sums['prototype']/sum(r['zero_mse'] for r in group),
            'prototype_mse_to_control_only':sums['prototype']/sums['control_only'],
            'prototype_variance_time_to_uniform':sum(r['metrics']['prototype']['variance_times_seconds'] for r in group)/sum(r['uniform_variance_time'] for r in group)})
    passed=all(r['prototype_mse_to_zero']<=.75 and r['prototype_mse_to_control_only']<=.9 and r['prototype_variance_time_to_uniform']<=.8 for r in summary) and all(r['metrics']['prototype']['variance_time_to_unpaid_uniform']<1 for r in rows)
    np.savez_compressed(rawout,**arrays)
    write_json(output,{'pass':bool(passed),'rows':rows,'summary':summary,'bridges':bridges,
        'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'raw_artifact_uri':rawout.relative_to(ROOT).as_posix(),'raw_artifact_sha256':file_hash(rawout),
        'training_examples_summarized_once':sum(len(y) for x,y in data.train.values()),'extra_prototype_forward_examples':examples,
        'new_local_probes':0,'new_independent_performance_runs':0,'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu,
        'gate':'Each seed pooled corrected-gradient MSE<=.75 zero and<=.9 control-only, full-update variance*time<=.8 unpaid uniform; all12 variance*time<1. Fixed six class centroids with actual train priors; no representation/phase grid.',
        'limitations':'Once-only summary costs and bytes are not yet measured and omitted only as an optimistic feasibility bound. Provisional server109 is a future minimum and must be measured including current model/control access and copies. No summaries are yet legal/free policy inputs. Current model prototype gradients approximate nonlinear within-class distributions. Full current gradients and updates evaluate selections only. Bridges repeat old open evaluations, not independent seeds or F1 improvement.'})
    print(json.dumps({'pass':bool(passed),'summary':summary}),flush=True)
