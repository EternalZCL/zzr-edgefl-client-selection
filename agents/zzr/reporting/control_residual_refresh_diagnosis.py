"""Evaluate actual next control refreshes offline, never return probes to policy."""
import copy,json,statistics as st,subprocess,sys,time
from pathlib import Path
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
    from baselines.uniform import UniformPolicy
    from agents.zzr.reporting.forecast_utility_diagnosis import rank_inclusions
    output=ROOT/'agents/zzr/evidence/control-residual-refresh-diagnosis.json';rawout=ROOT/'artifacts/zzr-diagnostics/control-residual-refresh-v1.npz'
    if output.exists() or rawout.exists():raise FileExistsError('Retain original diagnosis')
    evidence=load_json(ROOT/'agents/zzr/evidence/control-staleness-diagnosis.json');raw=ROOT/evidence['raw_artifact_uri']
    assert file_hash(raw)==evidence['raw_artifact_sha256'];arrays=np.load(raw,allow_pickle=False)
    cfg=load_json(ROOT/'configs/benchmark/hapt_v1.json');cost=load_json(ROOT/'configs/system/cost_model.json');p,_=rank_inclusions()
    original_train,original_controls=sim.train_local,sim.scaffold_controls
    rows=[];saved={};bridges=[];probes=0;start=time.perf_counter();cpu=time.process_time()
    def head(values):return torch.cat([values[k].detach().reshape(-1) for k in ('2.weight','2.bias')]).double().numpy()
    def same(a,b):
        if isinstance(a,torch.Tensor):return torch.equal(a,b)
        if isinstance(a,dict):return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
        return a==b
    for index,seed in enumerate((11,22,33),1):
        folder=ROOT/'artifacts'/f'zzr-r27-phased-forecast-v1-{index:03d}';cp=folder/'checkpoint.pt';sha=file_hash(cp)
        old=torch.load(cp,weights_only=True,map_location='cpu');data=load_prepared(ROOT,scenario='natural_heterogeneous',seed=seed);ids=sorted(data.train)
        by_tensor={x.data_ptr():c for c,(x,y) in data.train.items()};controls={};rngs={};active={};calls=0;checked=0;predicted={}
        def capture_train(model,dataset,generator,protocol,**kwargs):
            global calls,probes
            rnd=calls//6+1;c=by_tensor[dataset[0].data_ptr()];active.update(client=c,round=rnd)
            if rnd in (25,50,75,100) and calls%6==0:
                assert sorted(controls)==sorted(rngs)==ids
                current={k:v.detach().clone() for k,v in model.state_dict().items()};real_rng=generator.get_state().clone();global_rng=torch.random.get_rng_state().clone()
                np.testing.assert_array_equal(np.stack([head(controls[client]) for client in ids]),arrays[f'control_{seed}_{rnd}'])
                shadow=copy.deepcopy(model);fresh=[]
                for client in ids:
                    shadow.load_state_dict(current);clone=torch.Generator();clone.set_state(rngs[client])
                    report=original_train(shadow,data.train[client],clone,protocol,server_control=kwargs['server_control'],client_control=controls[client]);assert report['steps']==4
                    updated,_=original_controls(current,shadow.state_dict(),kwargs['server_control'],controls[client],4,.1)
                    fresh.append(head(updated));probes+=1
                assert torch.equal(generator.get_state(),real_rng) and torch.equal(torch.random.get_rng_state(),global_rng)
                fresh=np.stack(fresh);predicted[rnd]=fresh;saved[f'fresh_control_{seed}_{rnd}']=fresh
                old_c=arrays[f'control_{seed}_{rnd}'];g=arrays[f'current_gradient_{seed}_{rnd}'];last=arrays[f'last_gradient_{seed}_{rnd}']
                old_error=np.square(old_c-g).sum(1);fresh_error=np.square(fresh-g).sum(1);gain=old_error-fresh_error;total=float(old_error.sum())
                metrics={'uniform':{'expected_error_after':float(total-.2*gain.sum()),'expected_reduction':float(.2*gain.sum())}}
                for name,score in [('high_residual',np.square(old_c-last).sum(1)),('low_residual',-np.square(old_c-last).sum(1)),('age',arrays[f'age_{seed}_{rnd}'])]:
                    order=np.argsort(-score,kind='stable');reduction=float(p@gain[order])
                    metrics[name]={'expected_error_after':total-reduction,'expected_reduction':reduction}
                rows.append({'seed':seed,'round':rnd,'old_error':total,'metrics':metrics});print(json.dumps(rows[-1]),flush=True)
            answer=original_train(model,dataset,generator,protocol,**kwargs);rngs[c]=generator.get_state().clone();calls+=1;return answer
        def capture_controls(before,after,server,local,steps,lr):
            global checked
            updated,delta=original_controls(before,after,server,local,steps,lr);c=active['client'];rnd=active['round']
            if rnd in predicted:np.testing.assert_array_equal(head(updated),predicted[rnd][ids.index(c)]);checked+=1
            controls[c]={k:v.detach().clone() for k,v in updated.items()};return updated,delta
        sim.train_local=capture_train;sim.scaffold_controls=capture_controls
        try:result=sim.run_experiment(ROOT,cfg,data,UniformPolicy(seed),cost,seed=seed,scaffold=True,max_rounds=None,budget_seconds=cfg['evaluation']['budget_sim_seconds'],capture_curve=True)
        finally:sim.train_local=original_train;sim.scaffold_controls=original_controls
        state=result['state']
        for key in ('model','logs','curve','server_control','client_controls','client_rng','policy'):assert same(state[key],old[key]),key
        assert result['summary']['mean_client_macro_f1']==load_json(folder/'summary.json')['mean_client_macro_f1'] and file_hash(cp)==sha and checked==24
        bridges.append({'seed':seed,'model_log_curve_controls_policy_rng_f1_exact':True,'actual_selected_next_control_checks':checked,'checkpoint_sha256':sha})
    summaries=[]
    for seed in (11,22,33):
        group=[r for r in rows if r['seed']==seed];total=sum(r['old_error'] for r in group)
        after={m:sum(r['metrics'][m]['expected_error_after'] for r in group) for m in ('high_residual','low_residual','age','uniform')}
        summaries.append({'seed':seed,'high_after_to_old':after['high_residual']/total,'high_after_to_uniform':after['high_residual']/after['uniform'],
            'high_after_to_age':after['high_residual']/after['age'],'all_after_to_old':{m:v/total for m,v in after.items()}})
    passed=all(r['high_after_to_old']<1 and r['high_after_to_uniform']<1 for r in summaries) and st.mean(r['high_after_to_uniform'] for r in summaries)<=.95 and sum(r['high_after_to_age']<1 for r in summaries)>=2
    np.savez_compressed(rawout,**saved)
    write_json(output,{'pass':passed,'rows':rows,'summaries':summaries,'bridges':bridges,'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'raw_input_uri':raw.relative_to(ROOT).as_posix(),'raw_input_sha256':file_hash(raw),'raw_output_uri':rawout.relative_to(ROOT).as_posix(),'raw_output_sha256':file_hash(rawout),
        'additional_local_probes':probes,'additional_probe_sgd_steps':4*probes,'new_independent_performance_runs':0,'diagnostic_replays':3,
        'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu,
        'gate':'High residual after-refresh error below old and below uniform for all3 seeds; mean ratio to uniform<=.95; beats age in>=2 seeds. Four existing snapshots and actual next private minibatches, no seed/phase search.',
        'limitations':'One actual next minibatch stream per client/state, evaluated offline only. Refresh control quality is not an F1 or convergence claim; no future training outcomes/validation influence selection. Repeated canonical open evaluations are deterministic reproductions. New telemetry costs and shared protocol remain unimplemented.'})
    print(json.dumps(summaries,indent=2));print('gate',passed,'probes',probes)
