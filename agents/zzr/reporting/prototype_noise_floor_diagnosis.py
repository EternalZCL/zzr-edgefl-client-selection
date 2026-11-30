"""Include irreducible minibatch uncertainty in the variance*time objective.

This changes the objective, not prototype count/representation or a fitted
weight. An orthogonal augmentation represents an additive variance constant
exactly. Independent diagnostic RNGs estimate conditional expected update
variance; they are never seen by the policy or counted as FL seeds.
"""
import copy,json,math,random,statistics as st,subprocess,sys,time
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json,file_hash
from flbench.research import write_json

def expected_variance(samples,groups=None):
    import numpy as np
    n,repeats,_=samples.shape;k=6
    means=samples.mean(1);centered=means-means.mean(0)
    within=float(np.square(samples-means[:,None,:]).sum()/(n*(repeats-1)))
    observed=(n-k)/(k*(n-1))*float(np.square(centered).sum()/n) if groups is None else st.mean(float(np.square(centered[g].mean(0)).sum()) for g in groups)
    between=observed-(1/k-1/n)*within/repeats
    return {'between_variance':between,'within_variance_per_client':within,'within_cohort_component':within/k,'total_variance':between+within/k}

if __name__=='__main__':
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    import torch
    import benchmark.simulator as sim
    from benchmark.data import load_prepared
    from benchmark.accounting import measure_round_cost
    from baselines.uniform import UniformPolicy
    from agents.zzr.forecast_partition import partition
    output=ROOT/'agents/zzr/evidence/prototype-noise-floor-diagnosis.json';rawout=ROOT/'artifacts/zzr-diagnostics/prototype-noise-floor-v1.npz'
    if output.exists() or rawout.exists():raise FileExistsError('Preserve original diagnosis')
    pe=load_json(ROOT/'agents/zzr/evidence/prototype-gradient-diagnosis.json');re=load_json(ROOT/'agents/zzr/evidence/risk-transfer-diagnosis.json')
    assert file_hash(ROOT/pe['raw_artifact_uri'])==pe['raw_artifact_sha256'] and file_hash(ROOT/re['raw_artifact_uri'])==re['raw_artifact_sha256']
    prior=np.load(ROOT/pe['raw_artifact_uri'],allow_pickle=False);real=np.load(ROOT/re['raw_artifact_uri'],allow_pickle=False)
    cfg=load_json(ROOT/'configs/benchmark/hapt_v1.json');cost=load_json(ROOT/'configs/system/cost_model.json');q=cost['selector_seconds']['oort']
    data=load_prepared(ROOT,scenario='natural_heterogeneous',evaluation_stage='development');ids=sorted(data.train)
    centroids=torch.from_numpy(prior['class_means']);priors=torch.from_numpy(prior['class_priors'])
    original_train,original_controls=sim.train_local,sim.scaffold_controls
    rows=[];arrays={};bridges=[];examples=0;probes=0;start,cpu=time.perf_counter(),time.process_time()
    def flat(s):return torch.cat([v.detach().reshape(-1) for v in s.values()]).double().numpy()
    def head(s):return torch.cat([s[k].detach().reshape(-1) for k in ('2.weight','2.bias')]).double().numpy()
    def same(a,b):
        if isinstance(a,torch.Tensor):return torch.equal(a,b)
        if isinstance(a,dict):return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
        return a==b
    def prototype(state,indices):
        global examples
        with torch.no_grad():
            h=torch.relu(torch.nn.functional.linear(centroids[indices],state['0.weight'],state['0.bias']))
            residual=torch.softmax(torch.nn.functional.linear(h,state['2.weight'],state['2.bias']),2)-torch.eye(6)[None,:,:]
            weighted=residual*priors[indices,:,None]
            g=torch.cat([torch.matmul(weighted.transpose(1,2),h).reshape(len(indices),-1),weighted.sum(1)],1)
        examples+=6*len(indices);return g.double().numpy()
    # The appended centered identity contributes exactly C for ANY six-subset.
    demo=np.eye(30)*np.sqrt(.137/(1/6-1/30));demo-=demo.mean(0)
    for indices in (list(range(6)),[0,6,12,18,24,29]):assert abs(float(np.square(demo[indices].mean(0)).sum())-.137)<1e-14
    # Constant-mean synthetic updates isolate the within-cohort component.
    toy=np.zeros((30,8,2));toy[:,::2,0]=1.;toy[:,1::2,0]=-1.
    result=expected_variance(toy,[list(range(i,i+6)) for i in range(0,30,6)])
    assert abs(result['total_variance']-(1/6-(1/6-1/30)/8)*8/7)<1e-14
    for index,seed in enumerate((11,22,33),1):
        folder=ROOT/'artifacts'/f'zzr-r27-phased-forecast-v1-{index:03d}';cp=folder/'checkpoint.pt';sha=file_hash(cp)
        old=torch.load(cp,weights_only=True,map_location='cpu');infos=sim.client_metadata(cfg,data,seed);speeds=np.array([i.compute_time_multiplier for i in infos]);log=old['logs'][0]
        by_tensor={x.data_ptr():c for c,(x,y) in data.train.items()};controls={};last_prototype={};active={};calls=0;checked=0
        def duration(speed,paid):
            c=dict(cost);c['server_round_seconds']+=cost['scaffold_server_extra_seconds']+(109*q if paid else cost['selector_seconds']['uniform']);c['reference_train_step_seconds']=cost['scaffold_train_step_seconds']
            return measure_round_cost(cfg,[SimpleNamespace(client_id=i,compute_time_multiplier=speed) for i in range(6)],{i:(log['down_bytes']//6,log['up_bytes']//6) for i in range(6)},c)['sim_seconds']
        baseline=0.;previous=0.
        for speed in (1,4,16):
            p=math.comb(int(sum(speeds<=speed)),6)/math.comb(30,6);baseline+=(p-previous)*duration(speed,False);previous=p
        slope=4*cost['scaffold_train_step_seconds'];intercept=duration(1,True)-slope
        def capture(model,dataset,generator,protocol,**kwargs):
            global calls,checked,probes
            rnd=calls//6+1;c=by_tensor[dataset[0].data_ptr()];wanted=rnd in (25,50,75,100)
            active['client']=c
            if wanted and calls%6==0:
                current={k:v.detach().clone() for k,v in model.state_dict().items()};g=prototype(current,list(range(30)))
                np.testing.assert_array_equal(g,prior[f'prototype_gradient_{seed}_{rnd}'])
                control=np.stack([head(controls[i]) for i in ids]);last=np.stack([last_prototype[i] for i in ids]);forecast=g-control
                noise_floor=float(np.square(control-last).sum(1).mean()/6)
                augmented=np.concatenate([forecast,np.eye(30)*np.sqrt(noise_floor/(1/6-1/30))],axis=1)
                order=list(range(30));random.Random(2026113000+seed*100+rnd).shuffle(order);groups={};times={}
                for name,vectors in [('noise',augmented),('zero',forecast)]:
                    gs,stats=partition(vectors[order],speeds[order],intercept=intercept,slope=slope)
                    groups[name]=[[order[int(i)] for i in group] for group in gs]
                    times[name]=st.mean(duration(float(speeds[group].max()),True) for group in groups[name])
                np.testing.assert_array_equal(np.array(groups['zero']),prior[f'prototype_groups_{seed}_{rnd}'])
                private=generator.get_state().clone();global_rng=torch.random.get_rng_state().clone();shadow=copy.deepcopy(model);samples=[]
                for client in ids:
                    draws=[]
                    for rep in range(8):
                        shadow.load_state_dict(current)
                        diag_seed=20261130+seed*1000000+rnd*1000+client*10+rep
                        clone=torch.Generator().manual_seed(diag_seed)
                        report=original_train(shadow,data.train[client],clone,cfg,server_control=kwargs['server_control'],client_control=controls[client]);assert report['steps']==4
                        draws.append(flat(current)-flat(shadow.state_dict()));probes+=1
                    samples.append(draws)
                samples=np.array(samples)
                assert torch.equal(private,generator.get_state()) and torch.equal(global_rng,torch.random.get_rng_state())
                metrics={'uniform':{**expected_variance(samples),'seconds':baseline}}
                for name in groups:metrics[name]={**expected_variance(samples,groups[name]),'seconds':times[name]}
                for v in metrics.values():v['variance_times_seconds']=v['total_variance']*v['seconds']
                difference=metrics['zero']['variance_times_seconds']-metrics['noise']['variance_times_seconds'];deleted=[]
                for rep in range(8):
                    subset=np.delete(samples,rep,axis=1)
                    deleted.append(expected_variance(subset,groups['zero'])['total_variance']*times['zero']-expected_variance(subset,groups['noise'])['total_variance']*times['noise'])
                se=float(np.sqrt(7/8*np.square(np.array(deleted)-np.mean(deleted)).sum()))
                row={'seed':seed,'round':rnd,'proxy_head_uncertainty_floor':noise_floor,'metrics':metrics,
                    'noise_to_uniform':metrics['noise']['variance_times_seconds']/metrics['uniform']['variance_times_seconds'],
                    'noise_to_zero':metrics['noise']['variance_times_seconds']/metrics['zero']['variance_times_seconds'],
                    'zero_minus_noise':difference,'jackknife_mc_se_difference':se}
                rows.append(row)
                arrays[f'full_update_samples_{seed}_{rnd}']=samples;arrays[f'noise_groups_{seed}_{rnd}']=np.array(groups['noise']);arrays[f'last_prototype_{seed}_{rnd}']=last
                print(json.dumps({k:row[k] for k in ('seed','round','noise_to_uniform','noise_to_zero','jackknife_mc_se_difference')}),flush=True)
            active['prototype']=prototype(model.state_dict(),[ids.index(c)])[0]
            before={k:v.detach().clone() for k,v in model.state_dict().items()} if wanted else None
            answer=original_train(model,dataset,generator,protocol,**kwargs)
            if wanted:np.testing.assert_array_equal(flat(before)-flat(model.state_dict()),real[f'full_updates_{seed}_{rnd}'][ids.index(c)]);checked+=1
            calls+=1;return answer
        def control_capture(before,after,server,local,steps,lr):
            updated,delta=original_controls(before,after,server,local,steps,lr);c=active['client']
            controls[c]={k:v.detach().clone() for k,v in updated.items()};last_prototype[c]=active['prototype']
            return updated,delta
        sim.train_local=capture;sim.scaffold_controls=control_capture
        try:result=sim.run_experiment(ROOT,cfg,data,UniformPolicy(seed),cost,seed=seed,scaffold=True,max_rounds=None,budget_seconds=cfg['evaluation']['budget_sim_seconds'],capture_curve=True)
        finally:sim.train_local=original_train;sim.scaffold_controls=original_controls
        for key in ('model','logs','curve','server_control','client_controls','client_rng','policy'):assert same(result['state'][key],old[key]),key
        assert file_hash(cp)==sha and checked==24 and result['summary']['mean_client_macro_f1']==load_json(folder/'summary.json')['mean_client_macro_f1']
        bridges.append({'seed':seed,'checkpoint_sha256':sha,'all_state_bridge':True,'actual_full_update_checks':checked})
    summary=[]
    for seed in (11,22,33):
        group=[r for r in rows if r['seed']==seed];totals={m:sum(r['metrics'][m]['variance_times_seconds'] for r in group) for m in ('noise','zero','uniform')}
        summary.append({'seed':seed,'noise_to_uniform':totals['noise']/totals['uniform'],'noise_to_zero':totals['noise']/totals['zero']})
    lower=sum(r['zero_minus_noise'] for r in rows)-1.96*sum(r['jackknife_mc_se_difference']**2 for r in rows)**.5
    passed=all(r['noise_to_uniform']<=.8 and r['noise_to_zero']<=.95 for r in summary) and all(r['noise_to_uniform']<1 and all(v['total_variance']>0 for v in r['metrics'].values()) for r in rows) and lower>0
    np.savez_compressed(rawout,**arrays)
    write_json(output,{'pass':bool(passed),'rows':rows,'summary':summary,'bridges':bridges,'pooled_zero_minus_noise_mc_lower95':lower,
        'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'raw_artifact_uri':rawout.relative_to(ROOT).as_posix(),'raw_artifact_sha256':file_hash(rawout),
        'additional_local_probes':probes,'additional_probe_sgd_steps':4*probes,'extra_prototype_forward_examples':examples,'new_independent_performance_runs':0,
        'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu,'identity_and_within_correction_checks':True,
        'gate':'All3 expected full-update variance*time ratios<=.8 unpaid uniform and<=.95 zero-floor; all12 unpaid ratios<1; positive total variances; pooled jackknife MC-only lower95 of zero-minus-noise>0. Exactly8 independently seeded training probes/client/state; no repeat-count or coefficient search.',
        'limitations':'Original zero-floor single-stream gate remains failed and no performance run is authorized by it. New objective includes an uncertainty allowance estimated from old prototype-control residuals, not a proven pure minibatch variance. Negative MC-corrected between components are retained. New proxy current-model/control access and once-only summary fees remain unimplemented; server109 provisional floor and omitted initial costs are optimistic. No independent data/FL performance evidence.'})
    print(json.dumps({'pass':bool(passed),'summary':summary,'mc_lower95':lower,'probe_steps':4*probes}),flush=True)
