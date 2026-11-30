"""Offline calibrated refresh utility on actual R29 high-residual trajectories.

Cache a fixed-model head-gradient noise estimate only at actual paid visits;
never expose this new diagnostic to the frozen original policy.
"""
import json,math,statistics as st,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json,file_hash
from flbench.research import write_json

def expected_centered(error,mean_delta,mean_norm,p,pair):
    import numpy as np
    n=len(error);summed=error.sum(0);off=pair.copy();np.fill_diagonal(off,0.)
    total=float(np.square(error).sum()+p@(2*(error*mean_delta).sum(1)+mean_norm))
    sum_squared=float(summed@summed+2*summed@(p@mean_delta)+p@mean_norm+np.sum(off*(mean_delta@mean_delta.T)))
    return total-sum_squared/n

if __name__=='__main__':
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    import torch
    import benchmark.trainer as trainer
    from benchmark.simulator import run_experiment,scaffold_controls
    from benchmark.data import load_prepared
    from benchmark.model import build_model
    from agents.zzr.run_study import load_policy
    from agents.zzr.reporting.forecast_utility_diagnosis import rank_inclusions
    output=ROOT/'agents/zzr/evidence/control-noise-calibration-diagnosis.json';raw=ROOT/'artifacts/zzr-diagnostics/control-noise-calibration-v1.npz'
    if output.exists() or raw.exists():raise FileExistsError('Retain original diagnosis')
    cfg=load_json(ROOT/'configs/benchmark/hapt_v1.json');cost=load_json(ROOT/'configs/system/cost_model.json');rank_p,rank_pair=rank_inclusions()
    saved_helper=trainer.full_training_control_residual;rows=[];arrays={};probes=0;inferences=0;examples=0;repeats=8
    started=time.perf_counter();cpu=time.process_time()
    def head(state):return torch.cat([state[k].detach().reshape(-1) for k in ('2.weight','2.bias')]).double().numpy()
    def stats(state,dataset):
        global inferences,examples
        x,y=dataset
        with torch.no_grad():
            hidden=torch.relu(torch.nn.functional.linear(x,state['0.weight'],state['0.bias']))
            residual=torch.softmax(torch.nn.functional.linear(hidden,state['2.weight'],state['2.bias']),1)
            residual[torch.arange(len(y)),y]-=1.
            g=torch.cat([(residual.T@hidden/len(y)).reshape(-1),residual.mean(0)]).double().numpy()
            second=float((residual.double().square().sum(1)*(hidden.double().square().sum(1)+1)).mean())
        population_variance=max(0.,second-float(g@g));inferences+=1;examples+=len(y)
        return g,population_variance/(cfg['training']['local_steps']*cfg['training']['batch_size'])
    def same(a,b):
        if isinstance(a,torch.Tensor):return torch.equal(a,b)
        if isinstance(a,dict):return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
        return a==b
    for index,seed in enumerate((11,22,33),7):
        folder=ROOT/'artifacts'/f'zzr-r29-control-residual-v1-{index:03d}';cp=folder/'checkpoint.pt';sha=file_hash(cp)
        old=torch.load(cp,weights_only=True,map_location='cpu');configuration=load_json(folder/'configuration.json')
        data=load_prepared(ROOT,scenario='natural_heterogeneous',seed=seed);ids=sorted(data.train);by_tensor={x.data_ptr():c for c,(x,y) in data.train.items()};cache={}
        def capture(reference,current,dataset,protocol,server,local):
            c=by_tensor[dataset[0].data_ptr()];g,variance=stats(reference,dataset)
            residual=saved_helper(reference,current,dataset,protocol,server,local)
            cache[c]={'residual':residual,'noise':variance};return residual
        trainer.full_training_control_residual=capture
        try:result=run_experiment(ROOT,cfg,data,load_policy(ROOT,configuration['method'],seed),cost,seed=seed,scaffold=True,max_rounds=None,capture_curve=True,budget_seconds=cfg['evaluation']['budget_sim_seconds'])
        finally:trainer.full_training_control_residual=saved_helper
        state=result['state']
        for key in ('model','logs','curve','server_control','client_controls','client_rng','policy'):assert same(state[key],old[key]),key
        assert result['summary']['mean_client_macro_f1']==load_json(folder/'summary.json')['mean_client_macro_f1'] and file_hash(cp)==sha
        assert {c:cache[c]['residual'] for c in ids}==old['policy']['cache']
        gradient=np.stack([stats(old['model'],data.train[c])[0] for c in ids]);controls=np.stack([head(old['client_controls'][c]) for c in ids]);error=controls-gradient
        fresh=[];global_rng=torch.random.get_rng_state().clone();model=build_model(cfg);torch.random.set_rng_state(global_rng)
        for c in ids:
            generator=torch.Generator();generator.set_state(old['client_rng'][c]);client=[]
            for _ in range(repeats):
                model.load_state_dict(old['model'])
                report=trainer.train_local(model,data.train[c],generator,cfg,server_control=old['server_control'],client_control=old['client_controls'][c]);assert report['steps']==4
                updated,_=scaffold_controls(old['model'],model.state_dict(),old['server_control'],old['client_controls'][c],4,.1)
                client.append(head(updated));probes+=1
            fresh.append(client)
        assert torch.equal(global_rng,torch.random.get_rng_state()) and file_hash(cp)==sha
        fresh=np.array(fresh);delta=fresh-controls[:,None,:];mu=delta.mean(1);norm=np.square(delta).sum(2);mean_norm=norm.mean(1)
        residual=np.array([cache[c]['residual'] for c in ids]);noise=np.array([cache[c]['noise'] for c in ids]);excess=residual-noise
        inclusion={};metrics={};before=float(np.square(error-error.mean(0)).sum())
        for name,score in [('raw',residual),('excess',excess)]:
            order=np.argsort(-score,kind='stable');p=np.empty(30);pair=np.empty((30,30));p[order]=rank_p;pair[np.ix_(order,order)]=rank_pair
            inclusion[name]=(p,pair);metrics[name]=expected_centered(error,mu,mean_norm,p,pair)
        up=np.full(30,.2);uj=np.full((30,30),6*5/(30*29));np.fill_diagonal(uj,.2);metrics['uniform']=expected_centered(error,mu,mean_norm,up,uj)
        dp=inclusion['raw'][0]-inclusion['excess'][0];dj=inclusion['raw'][1]-inclusion['excess'][1];np.fill_diagonal(dj,0.)
        a=2*dp[:,None]*(error-error.mean(0))-2/30*(dj@mu);b=(1-1/30)*dp
        influence=((delta-mu[:,None,:])*a[:,None,:]).sum(2)+(norm-mean_norm[:,None])*b[:,None]
        se=math.sqrt(float(influence.var(1,ddof=1).sum()/repeats));difference=metrics['raw']-metrics['excess']
        # This deletion identity independently checks the per-client influence.
        mm=mu.copy();qq=mean_norm.copy();mm[0]=delta[0,1:].mean(0);qq[0]=norm[0,1:].mean()
        deleted=expected_centered(error,mm,qq,*inclusion['raw'])-expected_centered(error,mm,qq,*inclusion['excess'])
        assert abs(deleted-(difference-influence[0,0]/(repeats-1)))<1e-10
        rows.append({'seed':seed,'centered_error_before':before,'expected_centered_after':metrics,'excess_to_raw_after':metrics['excess']/metrics['raw'],
            'raw_minus_excess_after':difference,'approx_mc_standard_error_of_difference':se,
            'exact_original_model_log_curve_controls_policy_rng_f1':True,'checkpoint_sha256':sha,'replayed_rounds':len(old['logs'])})
        for name,value in [('fresh_controls',fresh),('old_controls',controls),('current_gradient',gradient),('last_residual',residual),('last_noise',noise)]:arrays[f'{name}_{seed}']=value
        print(json.dumps(rows[-1]),flush=True)
    pooled=sum(r['raw_minus_excess_after'] for r in rows);se=math.sqrt(sum(r['approx_mc_standard_error_of_difference']**2 for r in rows))
    passed=all(r['raw_minus_excess_after']>0 and r['expected_centered_after']['excess']<r['centered_error_before'] for r in rows) and st.mean(r['excess_to_raw_after'] for r in rows)<=.97 and pooled-1.96*se>0
    np.savez_compressed(raw,**arrays)
    write_json(output,{'pass':bool(passed),'rows':rows,'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'pooled_mc_difference_lower95':pooled-1.96*se,'raw_artifact_uri':raw.relative_to(ROOT).as_posix(),'raw_artifact_sha256':file_hash(raw),
        'additional_local_probes':probes,'additional_probe_sgd_steps':4*probes,'extra_full_training_gradient_inferences':inferences,'extra_training_forward_examples':examples,
        'diagnostic_replays':3,'new_independent_performance_runs':0,'wall_seconds':time.perf_counter()-started,'cpu_seconds':time.process_time()-cpu,
        'gate':'All3 excess-score expected centered after errors lower than raw score and old state; mean excess/raw<=.97; pooled approximate MC-only lower95 of raw-minus-excess>0. Fixed8 future replicates/client and pool12.',
        'limitations':'Noise formula is exact for fixed-model i.i.d. head minibatch gradients; actual four-step paths move parameters and controls. Extra statistic is not yet a deployable paid interface. Eight sequential nonoverlapping private RNG blocks are conditional MC, not new FL seeds. Only training inputs, deterministic replay of old open evaluations, no future probe feedback to policy. Approximate MC bound is not data/seed generalization.'})
    print('gate',bool(passed),'probes',probes,'pooled MC lower',pooled-1.96*se)
