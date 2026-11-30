"""Separate control-estimation error and model-drift error in exact replays.

Extra full-training-set head-gradient inference is offline only, never feedback.
"""
import json,math,statistics as st,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json,file_hash
from flbench.research import write_json

if __name__=='__main__':
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    import torch
    from scipy.stats import spearmanr
    import benchmark.simulator as sim
    from benchmark.data import load_prepared
    from baselines.uniform import UniformPolicy
    from agents.zzr.reporting.forecast_utility_diagnosis import rank_inclusions
    output=ROOT/'agents/zzr/evidence/control-staleness-diagnosis.json';raw=ROOT/'artifacts/zzr-diagnostics/control-staleness-v1.npz'
    if output.exists() or raw.exists():raise FileExistsError('Preserve original diagnosis')
    cfg=load_json(ROOT/'configs/benchmark/hapt_v1.json');cost=load_json(ROOT/'configs/system/cost_model.json');p,_=rank_inclusions()
    original_train,original_controls=sim.train_local,sim.scaffold_controls
    rows=[];arrays={};bridges=[];gradient_calls=0;gradient_examples=0;start=time.perf_counter();cpu=time.process_time()
    def head(state):return torch.cat([state[k].detach().reshape(-1) for k in ('2.weight','2.bias')]).double().numpy()
    def gradient(state,dataset):
        global gradient_calls,gradient_examples
        x,y=dataset
        with torch.no_grad():
            h=torch.relu(torch.nn.functional.linear(x,state['0.weight'],state['0.bias']))
            residual=torch.softmax(torch.nn.functional.linear(h,state['2.weight'],state['2.bias']),1)
            residual[torch.arange(len(y)),y]-=1
            value=torch.cat([(residual.T@h/len(y)).reshape(-1),residual.mean(0)]).double().numpy()
        gradient_calls+=1;gradient_examples+=len(y);return value
    for index,seed in enumerate((11,22,33),1):
        folder=ROOT/'artifacts'/f'zzr-r27-phased-forecast-v1-{index:03d}';cp=folder/'checkpoint.pt';sha=file_hash(cp)
        old=torch.load(cp,weights_only=True,map_location='cpu');data=load_prepared(ROOT,scenario='natural_heterogeneous',seed=seed)
        by_tensor={x.data_ptr():c for c,(x,y) in data.train.items()};history={};active={};calls=0
        def capture_train(model,dataset,generator,protocol,**kwargs):
            global calls
            rnd=calls//6+1;c=by_tensor[dataset[0].data_ptr()];state=model.state_dict();current=head(state)
            if rnd in (25,50,75,100) and calls%6==0:
                ids=sorted(data.train);assert sorted(history)==ids
                g=np.stack([gradient(state,data.train[client]) for client in ids]);last=np.stack([history[client]['gradient'] for client in ids])
                controls=np.stack([history[client]['control'] for client in ids]);noise=controls-last;drift=last-g;total=controls-g
                np.testing.assert_allclose(total,noise+drift,atol=1e-12,rtol=0)
                target=np.square(drift).sum(1);gap=np.array([np.square(current-history[client]['head']).sum() for client in ids])
                age=np.array([rnd-history[client]['round'] for client in ids]);error=float(np.square(total).sum());drift_sum=float(np.square(drift).sum())
                metrics={}
                for name,score in [('head_gap',gap),('age',age)]:
                    order=np.argsort(-score,kind='stable')
                    metrics[name]={'spearman_with_true_drift':float(spearmanr(score,target).statistic),
                        'expected_drift_captured_to_uniform':float(p@target[order]/6/target.mean())}
                rows.append({'seed':seed,'round':rnd,'sum_total_error_squared':error,'sum_drift_squared':drift_sum,
                    'sum_old_estimation_error_squared':float(np.square(noise).sum()),'cross_term':float(2*(noise*drift).sum()),
                    'drift_to_total_error_squared':drift_sum/error,'metrics':metrics})
                for name,value in [('current_gradient',g),('last_gradient',last),('control',controls),('head_gap',gap),('age',age)]:arrays[f'{name}_{seed}_{rnd}']=value
                print(json.dumps(rows[-1]),flush=True)
            active.update(client=c,head=current,gradient=gradient(state,dataset),round=rnd)
            report=original_train(model,dataset,generator,protocol,**kwargs);calls+=1;return report
        def capture_controls(before,after,server,local,steps,lr):
            updated,delta=original_controls(before,after,server,local,steps,lr)
            history[active['client']]={'head':active['head'],'gradient':active['gradient'],'round':active['round'],'control':head(updated)}
            return updated,delta
        sim.train_local=capture_train;sim.scaffold_controls=capture_controls
        try:result=sim.run_experiment(ROOT,cfg,data,UniformPolicy(seed),cost,seed=seed,scaffold=True,max_rounds=None,budget_seconds=cfg['evaluation']['budget_sim_seconds'],capture_curve=True)
        finally:sim.train_local=original_train;sim.scaffold_controls=original_controls
        assert result['state']['logs']==old['logs'] and result['state']['curve']==old['curve']
        assert all(torch.equal(v,old['model'][k]) for k,v in result['state']['model'].items())
        assert all(torch.equal(v,old['client_rng'][c]) for c,v in result['state']['client_rng'].items())
        assert file_hash(cp)==sha and result['summary']['mean_client_macro_f1']==load_json(folder/'summary.json')['mean_client_macro_f1']
        bridges.append({'seed':seed,'exact_model_log_curve_rng_f1':True,'checkpoint_sha256':sha,'replayed_rounds':calls//6})
    summaries=[]
    for seed in (11,22,33):
        group=[r for r in rows if r['seed']==seed]
        summaries.append({'seed':seed,'drift_fraction':sum(r['sum_drift_squared'] for r in group)/sum(r['sum_total_error_squared'] for r in group),
            'mean_head_gap_correlation':st.mean(r['metrics']['head_gap']['spearman_with_true_drift'] for r in group),
            'head_gap_capture':st.mean(r['metrics']['head_gap']['expected_drift_captured_to_uniform'] for r in group),
            'age_capture':st.mean(r['metrics']['age']['expected_drift_captured_to_uniform'] for r in group)})
    passed=all(r['drift_fraction']>=.25 and r['mean_head_gap_correlation']>=.5 and r['head_gap_capture']>=1.2 for r in summaries) and sum(r['head_gap_capture']>r['age_capture'] for r in summaries)>=2
    np.savez_compressed(raw,**arrays)
    write_json(output,{'pass':passed,'rows':rows,'summaries':summaries,'bridges':bridges,
        'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'raw_artifact_uri':raw.relative_to(ROOT).as_posix(),'raw_artifact_sha256':file_hash(raw),
        'extra_full_client_head_gradient_inferences':gradient_calls,'extra_training_forward_examples':gradient_examples,'additional_sgd_probes':0,
        'new_independent_performance_runs':0,'deterministic_replays':3,'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu,
        'gate':'Each seed pooled drift/total squared error>=.25, mean gap-vs-drift rho>=.5 and expected drift capture>=1.2; gap beats age capture in>=2 seeds. Four snapshots25/50/75/100 fixed.',
        'limitations':'Squared norms have a cross term: drift_fraction is not a nonnegative additive variance decomposition. Old estimation error includes stochastic minibatches and the within-local four-step path. Refresh itself introduces new stochastic error. Full30 training gradients are offline-only and never passed to selector. Exact replays repeat existing open evaluations, not independent performance evidence.'})
    print(json.dumps(summaries,indent=2));print('gate',passed)
