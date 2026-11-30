"""Selected local-endpoint gradients as a fresher direction estimate.

At a completed uniform round, D=mean(cache)+mean_selected(fresh-cache).
The endpoint version estimates the population of potential local-endpoint
gradients, NOT the gradient at the actual aggregated global model. Test that
approximation explicitly. Before-training CV is the same-information control.
All full-gradient measurements are extra diagnostic work, not free feedback.
"""
import copy
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import file_hash,load_json
from flbench.research import write_json


def main():
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    import torch
    import benchmark.simulator as sim
    from benchmark.data import load_prepared
    from benchmark.accounting import measure_round_cost
    from baselines.uniform import UniformPolicy
    from scipy.stats import spearmanr
    from agents.zzr.test_compact_forecast import same
    output=ROOT/'agents/zzr/evidence/endpoint-gradient-direction-diagnosis.json'
    rawout=ROOT/'artifacts/zzr-diagnostics/endpoint-gradient-direction-v1.npz'
    if output.exists() or rawout.exists(): raise FileExistsError('Preserve original endpoint-gradient diagnosis')
    source=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    uri=Path(__file__).relative_to(ROOT).as_posix()
    assert subprocess.check_output(['git','show',source+':'+uri],cwd=ROOT)==Path(__file__).read_bytes()
    evidence=[load_json(ROOT/'agents/zzr/evidence'/name) for name in
              ['prototype-noise-floor-diagnosis.json','covariance-path-diagnosis.json',
               'empirical-gradient-transport-diagnosis.json','local-gain-utility-diagnosis.json',
               'utility-information-diagnosis.json']]
    for e in evidence: assert file_hash(ROOT/e['raw_artifact_uri'])==e['raw_artifact_sha256']
    samples,states,empirical,utility,info=[np.load(ROOT/e['raw_artifact_uri'],allow_pickle=False) for e in evidence]
    cfg=load_json(ROOT/'configs/benchmark/hapt_v1.json');cost=load_json(ROOT/'configs/system/cost_model.json')
    data=load_prepared(ROOT,scenario='natural_heterogeneous',evaluation_stage='development')
    ids=sorted(data.train);by_tensor={x.data_ptr():c for c,(x,_) in data.train.items()}
    original_train,original_controls=sim.train_local,sim.scaffold_controls
    def flat(s): return torch.cat([v.detach().flatten() for v in s.values()]).double().numpy()
    # Exact finite-population CV identity, irrespective of the cache values.
    import itertools
    cache=np.arange(15,dtype=float).reshape(5,3);fresh=cache**2/10
    estimates=[cache.mean(0)+(fresh[list(s)]-cache[list(s)]).mean(0) for s in itertools.combinations(range(5),2)]
    np.testing.assert_allclose(np.mean(estimates,0),fresh.mean(0),atol=1e-12,rtol=0)
    rows,arrays,bridges=[],{},[]
    gradient_passes=0;gradient_examples=0;replay_rounds=0
    start,cpu=time.perf_counter(),time.process_time()
    for index,seed in enumerate((11,22,33),1):
        folder=ROOT/'artifacts'/f'zzr-r27-phased-forecast-v1-{index:03d}'
        cp=folder/'checkpoint.pt';cp_sha=file_hash(cp)
        old=torch.load(cp,weights_only=True,map_location='cpu');summary=load_json(folder/'summary.json')
        speed=np.array([summary['speed_multipliers'][str(c)] for c in ids]);log=old['logs'][0]
        def duration(s):
            effective=dict(cost)
            effective['server_round_seconds']+=cost['scaffold_server_extra_seconds']+cost['selector_seconds']['uniform']
            effective['reference_train_step_seconds']=cost['scaffold_train_step_seconds']
            return measure_round_cost(cfg,[SimpleNamespace(client_id=i,compute_time_multiplier=s) for i in range(6)],
                {i:(log['down_bytes']//6,log['up_bytes']//6) for i in range(6)},effective)['sim_seconds']
        times={s:duration(s) for s in (1,4,16)}
        assert abs(times[max(speed[c-1] for c in log['selected_clients'])]-log['sim_seconds_used'])<1e-12
        pre=np.zeros((30,3526));post=np.zeros_like(pre);controls={};active={};last_direction={};round_work={}
        calls=0;shadow=None
        def full_gradient(model,dataset):
            nonlocal shadow,gradient_passes,gradient_examples
            if shadow is None: shadow=copy.deepcopy(model)
            snapshot={n:v.detach().clone() for n,v in model.state_dict().items()}
            global_rng=torch.random.get_rng_state().clone()
            shadow.load_state_dict(snapshot);shadow.zero_grad(set_to_none=True)
            x,y=dataset
            torch.nn.functional.cross_entropy(shadow(x),y).backward()
            g=torch.cat([p.grad.detach().flatten() for p in shadow.parameters()]).double().numpy()
            assert np.isfinite(g).all() and same(model.state_dict(),snapshot)
            assert torch.equal(global_rng,torch.random.get_rng_state())
            gradient_passes+=1;gradient_examples+=len(y)
            return g
        def capture(model,dataset,generator,protocol,**kwargs):
            nonlocal calls
            rnd=calls//6+1;c=by_tensor[dataset[0].data_ptr()]
            if calls%6==0:
                if rnd in (25,50,75,100):
                    key=f'{seed}_{rnd}';server=flat(kwargs['server_control']);current=flat(model.state_dict())
                    ci=np.stack([controls[c] for c in ids])
                    np.testing.assert_array_equal(current,states[f'model_{key}'])
                    np.testing.assert_array_equal(server,states[f'server_{key}'])
                    np.testing.assert_array_equal(ci,states[f'controls_{key}'])
                    np.testing.assert_array_equal(pre,empirical[f'gradient_{key}'])
                    assert last_direction['round']==rnd-1 and last_direction['round']>5
                    directions=dict(endpoint_cv=last_direction['post'],before_cv=last_direction['pre'],server=server)
                    true_gradient=utility[f'global_gradient_{key}']
                    heldout=samples[f'full_update_samples_{key}'][:,4:]
                    mean=heldout.mean(1);population=mean.mean(0)
                    us=np.einsum('crd,d->cr',heldout,true_gradient);values=us.mean(1)
                    pred=.4*(server+pre-ci)
                    pools=utility[f'pools_{key}'];selections={'random':pools[:,:6]};scores={}
                    for name,d in directions.items():
                        scores[name]=pred@d
                        selections[name]=np.stack([np.r_[p[0],p[1:][np.argsort(-scores[name][p[1:]],kind='stable')[:5]]] for p in pools])
                    np.testing.assert_array_equal(selections['server'],info[f'selected_historical_server_{key}'])
                    metrics={};coeff={};contributions={};durations={}
                    for name,s in selections.items():
                        g=values[s].mean(1);t=np.array([times[v] for v in speed[s].max(1)]);v=mean[s].mean((0,1))
                        rate=float(g.mean()/t.mean());coeff[name]=np.bincount(s.ravel(),minlength=30)/(512*6)/t.mean()
                        contributions[name]=g;durations[name]=t
                        metrics[name]=dict(progress_rate=rate,seconds=float(t.mean()),
                            mean_update_cosine_to_uniform=float(v@population/np.linalg.norm(v)/np.linalg.norm(population)))
                        if name!='random':
                            d=directions[name]
                            metrics[name].update(direction_cosine=float(d@true_gradient/np.linalg.norm(d)/np.linalg.norm(true_gradient)),
                                score_utility_spearman=float(spearmanr(scores[name],values).statistic))
                    scale=float(np.sqrt(np.mean(np.square(contributions['random']/durations['random']))))
                    for name in directions:
                        m=metrics[name];difference=m['progress_rate']-metrics['random']['progress_rate'];dc=coeff[name]-coeff['random']
                        assert abs(difference-float(dc@values))<1e-12
                        draw_se=float(np.sqrt(np.sum(dc**2*us.var(1,ddof=1)/4)))
                        influence=(contributions[name]-m['progress_rate']*durations[name])/durations[name].mean()
                        influence-=(contributions['random']-metrics['random']['progress_rate']*durations['random'])/durations['random'].mean()
                        m.update(rate_difference=difference,draw_mc_se=draw_se,pool_mc_se=float(influence.std(ddof=1)/np.sqrt(512)))
                        arrays[f'direction_{name}_{key}']=directions[name]
                        arrays[f'selected_{name}_{key}']=selections[name]
                    rows.append(dict(seed=seed,round=rnd,metrics=metrics,baseline_rms_rate=scale))
                    for name in ('base_pre','base_post','delta_pre','delta_post'):
                        arrays[f'{name}_{key}']=last_direction[name]
                    print(json.dumps(dict(seed=seed,round=rnd,endpoint_cos=metrics['endpoint_cv']['direction_cosine'],
                        before_cos=metrics['before_cv']['direction_cosine'],endpoint_rho=metrics['endpoint_cv']['score_utility_spearman'],
                        endpoint_rate_difference=metrics['endpoint_cv']['rate_difference'])),flush=True)
                round_work.clear();round_work.update(base_pre=pre.mean(0),base_post=post.mean(0),delta_pre=[],delta_post=[])
            private=generator.get_state().clone();gpre=full_gradient(model,dataset)
            assert torch.equal(private,generator.get_state())
            answer=original_train(model,dataset,generator,protocol,**kwargs)
            private=generator.get_state().clone();gpost=full_gradient(model,dataset)
            assert torch.equal(private,generator.get_state())
            active.update(client=c,pre=gpre,post=gpost,round=rnd)
            calls+=1
            return answer
        def capture_controls(before,after,server,local,steps,lr):
            updated,delta=original_controls(before,after,server,local,steps,lr);c=active['client'];j=c-1
            round_work['delta_pre'].append(active['pre']-pre[j]);round_work['delta_post'].append(active['post']-post[j])
            pre[j]=active['pre'];post[j]=active['post'];controls[c]=flat(updated)
            if len(round_work['delta_pre'])==6:
                last_direction.clear();last_direction['round']=active['round']
                for side in ('pre','post'):
                    base=round_work['base_'+side].copy();change=np.mean(round_work['delta_'+side],0)
                    last_direction[side]=base+change
                    last_direction['base_'+side]=base;last_direction['delta_'+side]=change
            return updated,delta
        sim.train_local,sim.scaffold_controls=capture,capture_controls
        try:
            result=sim.run_experiment(ROOT,cfg,data,UniformPolicy(seed),cost,seed=seed,scaffold=True,
                max_rounds=None,budget_seconds=cfg['evaluation']['budget_sim_seconds'],capture_curve=True)
        finally: sim.train_local,sim.scaffold_controls=original_train,original_controls
        for key in ('model','logs','curve','server_control','client_controls','client_rng','policy'):
            assert same(result['state'][key],old[key]),key
        assert file_hash(cp)==cp_sha and result['summary']['mean_client_macro_f1']==summary['mean_client_macro_f1']
        replay_rounds+=len(result['state']['logs'])
        bridges.append(dict(seed=seed,checkpoint_sha256=cp_sha,all_state_bridge=True,rounds=len(result['state']['logs'])))
    summary=[]
    for seed in (11,22,33):
        rs=[r for r in rows if r['seed']==seed]
        summary.append(dict(seed=seed,
            endpoint_mean_direction_cosine=float(np.mean([r['metrics']['endpoint_cv']['direction_cosine'] for r in rs])),
            before_mean_direction_cosine=float(np.mean([r['metrics']['before_cv']['direction_cosine'] for r in rs])),
            endpoint_mean_utility_spearman=float(np.mean([r['metrics']['endpoint_cv']['score_utility_spearman'] for r in rs])),
            endpoint_normalized_rate_improvement=sum(r['metrics']['endpoint_cv']['rate_difference'] for r in rs)/sum(r['baseline_rms_rate'] for r in rs),
            endpoint_minus_before_rate=sum(r['metrics']['endpoint_cv']['progress_rate']-r['metrics']['before_cv']['progress_rate'] for r in rs)))
    primary=[r['metrics']['endpoint_cv'] for r in rows]
    lower=sum(m['rate_difference'] for m in primary)-1.96*math.sqrt(sum(m['draw_mc_se']**2+m['pool_mc_se']**2 for m in primary))
    passed=(all(r['endpoint_mean_direction_cosine']>=.7 and r['endpoint_mean_utility_spearman']>=.5
                and r['endpoint_normalized_rate_improvement']>=.1 for r in summary)
            and sum(r['endpoint_minus_before_rate']>0 for r in summary)>=2
            and sum(m['direction_cosine']>0 for m in primary)>=9 and lower>0)
    np.savez_compressed(rawout,**arrays)
    write_json(output,dict(pass_direction_information=bool(passed),source_commit=source,source_sha256=file_hash(Path(__file__)),
        inputs=[dict(uri=e['raw_artifact_uri'],sha256=e['raw_artifact_sha256']) for e in evidence],
        raw_artifact_uri=rawout.relative_to(ROOT).as_posix(),raw_artifact_sha256=file_hash(rawout),
        rows=rows,summary=summary,bridges=bridges,primary_mc_only_lower95=lower,
        auxiliary_full_training_gradient_passes=gradient_passes,auxiliary_gradient_examples=gradient_examples,
        replay_real_sgd_steps=24*replay_rounds,auxiliary_sgd_steps=0,new_counterfactual_local_probes=0,
        new_independent_performance_runs=0,formal_extra_cost=None,
        wall_seconds=time.perf_counter()-start,cpu_seconds=time.process_time()-cpu,
        gate='Direction-information gate only: each3 endpoint mean true-gradientcos>=.7, heldout scoreSpearman>=.5, normalized first-order rate gain>=.1; >=2seed better than before-CV; >=9/12 positive directioncos; pooled conditional MC-only lower95>0. Fixed previous completed round, original full gradients, no mixing/lag/search. Passing still requires finite-step all-client CE and full fees before any F1 campaign.',
        limitations='Uniform six-client inclusion makes the CV formula unbiased for the population of local-endpoint gradients, not for the gradient at the random aggregated global model. Warmup is deterministic and excluded from the identity claim. New adaptive biased selection would require its exact inclusion probabilities in the direction estimator; this canonical diagnostic does not verify that trajectory. Both before and after full-gradient measurements/feedback/cache are extra paid work, currently omitted optimistically. Old failed utility tests remain failed; cosine to the original mean update is reported descriptively here, not relabeled as a pass. No gradient access to unselected current data in the proposed information path, no new independent F1.'))
    print(json.dumps(dict(pass_direction_information=bool(passed),summary=summary,mc_lower95=lower,
                          gradient_passes=gradient_passes,wall_seconds=time.perf_counter()-start)),flush=True)


if __name__=='__main__': main()
