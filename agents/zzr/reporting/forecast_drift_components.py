"""Oracle component replacements diagnose stale full-minibatch forecasts.

Every forecast uses the same next four private minibatches, cloned without
advancing real streams. Current-parameter replacements are offline oracle
interventions, not allowed free client queries or a deployable selector.
"""
import copy,json,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json,file_hash
from flbench.research import write_json


def main():
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    import torch
    import benchmark.simulator as sim
    from benchmark.data import load_prepared
    from baselines.uniform import UniformPolicy
    output=ROOT/'agents/zzr/evidence/forecast-drift-components.json'
    rawout=ROOT/'artifacts/zzr-diagnostics/forecast-drift-components-v1.npz'
    if output.exists() or rawout.exists():raise FileExistsError('Preserve existing diagnostic')
    source=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    script=Path(__file__).relative_to(ROOT).as_posix()
    assert subprocess.check_output(['git','show',source+':'+script],cwd=ROOT)==Path(__file__).read_bytes()
    evidence=load_json(ROOT/'agents/zzr/evidence/risk-transfer-diagnosis.json')
    assert file_hash(ROOT/evidence['raw_artifact_uri'])==evidence['raw_artifact_sha256']
    actual=np.load(ROOT/evidence['raw_artifact_uri'],allow_pickle=False)
    cfg=load_json(ROOT/'configs/benchmark/hapt_v1.json');cost=load_json(ROOT/'configs/system/cost_model.json')
    assert cfg['training']['local_steps']==4 and cfg['training']['initial_learning_rate']==.1
    data=load_prepared(ROOT,scenario='natural_heterogeneous',evaluation_stage='development');ids=sorted(data.train)
    original_train,original_controls=sim.train_local,sim.scaffold_controls
    rows=[];arrays={};bridges=[];probes=0;fresh_checks=0;start,cpu=time.perf_counter(),time.process_time()
    def flat(s):return torch.cat([v.detach().reshape(-1) for v in s.values()]).double().numpy()
    def clone(s):return {k:v.detach().clone() for k,v in s.items()}
    def same(a,b):
        if isinstance(a,torch.Tensor):return torch.equal(a,b)
        if isinstance(a,dict):return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
        return a==b
    names=('stale','server','head','hidden','fresh')
    for index,seed in enumerate((11,22,33),1):
        folder=ROOT/'artifacts'/f'zzr-r27-phased-forecast-v1-{index:03d}';cp=folder/'checkpoint.pt';sha=file_hash(cp)
        old=torch.load(cp,weights_only=True,map_location='cpu');by_tensor={x.data_ptr():c for c,(x,y) in data.train.items()}
        history={};controls={};rngs={};active={};calls=0;checked=0
        def capture(model,dataset,generator,protocol,**kwargs):
            nonlocal calls,checked,probes,fresh_checks
            rnd=calls//6+1;c=by_tensor[dataset[0].data_ptr()];wanted=rnd in (25,50,75,100)
            before=clone(model.state_dict())
            if wanted and calls%6==0:
                current=before;current_server=kwargs['server_control'];private=generator.get_state().clone();global_rng=torch.random.get_rng_state().clone()
                forecasts={m:[] for m in names};shadow=copy.deepcopy(model)
                for j,client in enumerate(ids):
                    previous=history[client]
                    for name in names:
                        state={k:(current[k] if name=='fresh' or (name=='head' and k.startswith('2.')) or (name=='hidden' and k.startswith('0.')) else previous['model'][k]) for k in current}
                        server=previous['server'] if name=='stale' else current_server
                        shadow.load_state_dict(state);g=torch.Generator();g.set_state(rngs[client])
                        report=original_train(shadow,data.train[client],g,protocol,server_control=server,client_control=controls[client]);assert report['steps']==4
                        update=flat(state)-flat(shadow.state_dict());probes+=1
                        if name=='fresh':
                            np.testing.assert_array_equal(update,actual[f'full_updates_{seed}_{rnd}'][j]);fresh_checks+=1
                        # A cached control innovation is restored with the current
                        # common server term; old server states differ by client.
                        forecasts[name].append(update+.4*(flat(current_server)-flat(server)))
                target=actual[f'full_updates_{seed}_{rnd}'];target=target-target.mean(0)
                zero=float(np.square(target).sum(1).mean());head_zero=float(np.square(target[:,-390:]).sum(1).mean());metrics={}
                for name in names:
                    p=np.stack(forecasts[name]);centered=p-p.mean(0);err=centered-target
                    mse=float(np.square(err).sum(1).mean())
                    metrics[name]={'centered_mse':mse,'mse_to_zero':mse/zero,
                                   'head390_mse_to_zero':float(np.square(err[:,-390:]).sum(1).mean()/head_zero)}
                    arrays[f'{name}_{seed}_{rnd}']=p
                arrays[f'old_model_{seed}_{rnd}']=np.stack([flat(history[i]['model']) for i in ids])
                arrays[f'old_server_{seed}_{rnd}']=np.stack([flat(history[i]['server']) for i in ids])
                arrays[f'private_rng_{seed}_{rnd}']=np.stack([rngs[i].numpy() for i in ids])
                row={'seed':seed,'round':rnd,'zero_mse':zero,'metrics':metrics,
                     'ages':[rnd-history[i]['round'] for i in ids]};rows.append(row)
                assert same(current,model.state_dict()) and torch.equal(private,generator.get_state()) and torch.equal(global_rng,torch.random.get_rng_state())
                print(json.dumps({'seed':seed,'round':rnd,'mse_zero':{n:metrics[n]['mse_to_zero'] for n in names}}),flush=True)
            active.update(client=c,before=before,server=clone(kwargs['server_control']),round=rnd)
            report=original_train(model,dataset,generator,protocol,**kwargs)
            if wanted:
                np.testing.assert_array_equal(flat(before)-flat(model.state_dict()),actual[f'full_updates_{seed}_{rnd}'][ids.index(c)]);checked+=1
            rngs[c]=generator.get_state().clone();calls+=1;return report
        def capture_controls(before,after,server,local,steps,lr):
            updated,delta=original_controls(before,after,server,local,steps,lr);c=active['client']
            controls[c]=clone(updated);history[c]={'model':active['before'],'server':active['server'],'round':active['round']}
            return updated,delta
        sim.train_local=capture;sim.scaffold_controls=capture_controls
        try:result=sim.run_experiment(ROOT,cfg,data,UniformPolicy(seed),cost,seed=seed,scaffold=True,max_rounds=None,budget_seconds=cfg['evaluation']['budget_sim_seconds'],capture_curve=True)
        finally:sim.train_local=original_train;sim.scaffold_controls=original_controls
        for key in ('model','logs','curve','server_control','client_controls','client_rng','policy'):assert same(result['state'][key],old[key]),key
        assert checked==24 and file_hash(cp)==sha and result['summary']['mean_client_macro_f1']==load_json(folder/'summary.json')['mean_client_macro_f1']
        bridges.append({'seed':seed,'checkpoint_sha256':sha,'exact_state_bridge':True,'exact_actual_selected_updates':checked})
    summary=[]
    for seed in (11,22,33):
        group=[r for r in rows if r['seed']==seed];total={m:sum(r['metrics'][m]['centered_mse'] for r in group) for m in names}
        zero=sum(r['zero_mse'] for r in group)
        summary.append({'seed':seed,'mse_to_zero':{m:total[m]/zero for m in names},
                        'mse_to_stale':{m:total[m]/total['stale'] for m in names},'head_to_hidden':total['head']/total['hidden']})
    passed=all(r['mse_to_zero']['head']<=.5 and r['mse_to_stale']['head']<=.5 for r in summary)
    passed &= sum(r['head_to_hidden']<1 for r in summary)>=2 and all(r['metrics']['head']['mse_to_zero']<1 for r in rows)
    np.savez_compressed(rawout,**arrays)
    write_json(output,{'pass_head_drift_hypothesis':bool(passed),'source_commit':source,'rows':rows,'summary':summary,'bridges':bridges,
                       'raw_artifact_uri':rawout.relative_to(ROOT).as_posix(),'raw_artifact_sha256':file_hash(rawout),
                       'input_uri':evidence['raw_artifact_uri'],'input_sha256':evidence['raw_artifact_sha256'],
                       'additional_real_minibatch_shadow_calls':probes,'additional_shadow_sgd_steps':4*probes,'fresh_exact_array_checks':fresh_checks,
                       'new_independent_performance_runs':0,'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu,
                       'gate':'Head+current-server replacement: all3 pooled full3526 MSE<=.5 zero and<=.5 fully stale; head better than hidden replacement in>=2 seeds; all12 head/zero<1;360 exact fresh probes+72 exact actual updates+3 full bridges.',
                       'limitations':'All five paths use actual next4 private minibatches; real RNG is never advanced. Current replacements are offline component oracles requiring unselected-client current-model queries if deployed, not free historical feedback. Differences include nonlinear interactions and cannot be read as additive causal percentages. Gate tests whether cheap head-focused transport is worth prototyping, not the effectiveness of such an approximation. No new FL seeds or Macro-F1 improvement claim. Prior expected-path/full-shadow cost and accuracy gates remain failed.'})
    print(json.dumps({'pass_head_drift_hypothesis':bool(passed),'summary':summary,'shadow_calls':probes}),flush=True)


if __name__=='__main__':main()
