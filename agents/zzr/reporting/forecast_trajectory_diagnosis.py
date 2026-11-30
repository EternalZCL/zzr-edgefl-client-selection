"""Replay frozen R26 primary trajectories with explicitly offline full probes.

At rounds25/50/75/100, clone model/controls/private RNGs for30 next updates.
None of these extra observations are passed to the policy or real optimizer.
"""
import copy,json,math,random,subprocess,sys,time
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
    from agents.zzr.run_study import load_policy
    from agents.zzr.forecast_partition import partition
    raw=ROOT/'artifacts/zzr-diagnostics/forecast-trajectory-v1.npz'
    if raw.exists():raise FileExistsError('Preserve earlier diagnosis')
    saved_train,saved_controls=sim.train_local,sim.scaffold_controls
    rows=[];arrays={};total_probes=0;start=time.perf_counter();cpu=time.process_time();replays=[]
    for index,seed in enumerate((11,22,33),1):
        folder=ROOT/'artifacts'/f'zzr-r26-forecast-partition-v1-{index:03d}';cp=folder/'checkpoint.pt';sha=file_hash(cp)
        old=torch.load(cp,weights_only=True,map_location='cpu');config=load_json(folder/'configuration.json')
        cfg=config['protocol'];cost=config['costs'];method=config['method'];data=load_prepared(ROOT,scenario='natural_heterogeneous',seed=seed)
        p=load_policy(ROOT,method,seed);saved_select=p.select;ids=sorted(data.train)
        tensor_ids={x.data_ptr():c for c,(x,_) in data.train.items()};generators={};controls={};snapshots={};active={};real_calls=0;checked_updates=0
        wanted={25,50,75,100}
        def capture_select(clients,budget,history,num_clients=6):
            rnd=p.error_count+6
            if rnd in wanted:
                order=sorted(c.client_id for c in clients);clone=random.Random();clone.setstate(p._rng.getstate());clone.shuffle(order)
                vectors=p.cache[[p.rows[c] for c in order]].double().numpy()
                speeds={c.client_id:c.compute_time_multiplier for c in clients}
                gs,stats=partition(vectors,[speeds[c] for c in order],intercept=p.reference_time_intercept,slope=p.reference_time_slope)
                snapshots[rnd]={'groups':[[order[i] for i in g] for g in gs],
                    'forecast':p.cache[[p.rows[c] for c in ids]].double().numpy(),'speeds':speeds}
            answer=saved_select(clients,budget,history,num_clients)
            if rnd in wanted:assert answer in snapshots[rnd]['groups']
            return answer
        def capture_train(model,dataset,generator,protocol,**kwargs):
            global real_calls,total_probes,checked_updates
            c=tensor_ids[dataset[0].data_ptr()];rnd=real_calls//6+1;active['client']=c
            if rnd in wanted and real_calls%6==0:
                assert len(generators)==len(controls)==30 and torch.equal(generator.get_state(),generators[c])
                current={k:v.detach().clone() for k,v in model.state_dict().items()};rng=generator.get_state().clone();global_rng=torch.random.get_rng_state().clone()
                shadow=copy.deepcopy(model);updates=[]
                for client in ids:
                    shadow.load_state_dict(current);clone=torch.Generator();clone.set_state(generators[client])
                    report=saved_train(shadow,data.train[client],clone,protocol,server_control=kwargs['server_control'],client_control=controls[client])
                    assert report['steps']==4;total_probes+=1
                    updates.append(torch.cat([(current[k]-shadow.state_dict()[k]).reshape(-1) for k in current]).double().numpy())
                assert torch.equal(rng,generator.get_state()) and torch.equal(global_rng,torch.random.get_rng_state())
                actual=np.stack(updates);s=snapshots[rnd];s['updates']=actual
                assert sorted(c for group in s['groups'] for c in group)==ids
                groups=[[ids.index(c) for c in group] for group in s['groups']]
                centered=actual-actual.mean(0);uniform_var=float(.8/6*np.square(centered).sum()/29)
                var=float(np.mean([np.square(centered[g].mean(0)).sum() for g in groups]))
                forecast=s['forecast']-s['forecast'].mean(0);target=centered[:,3136:]/(.1*4)
                mse=float(np.square(forecast-target).sum()/np.square(target).sum())
                pred_uniform=.8/6*np.square(forecast).sum()/29
                pred_var=float(np.mean([np.square(forecast[g].mean(0)).sum() for g in groups]))
                paid=dict(cost);q=cost['selector_seconds']['oort'];settings=method['selector_config']
                paid['server_round_seconds']+=cost['scaffold_server_extra_seconds']+settings['cost_units']*q
                paid['reference_train_step_seconds']=cost['scaffold_train_step_seconds'];paid['reference_local_extra_seconds']=settings['local_cost_units']*q
                base=dict(cost);base['server_round_seconds']+=cost['scaffold_server_extra_seconds']+cost['selector_seconds']['uniform']
                base['reference_train_step_seconds']=cost['scaffold_train_step_seconds']
                baseline=torch.load(ROOT/'artifacts'/f'zzr-r25-head-forecast-v1-{index:03d}'/'checkpoint.pt',weights_only=True,map_location='cpu')
                def duration(speed,forecast_paid):
                    log=(old if forecast_paid else baseline)['logs'][0]
                    clients=[SimpleNamespace(client_id=j,compute_time_multiplier=speed) for j in range(6)]
                    return measure_round_cost(cfg,clients,{j:(log['down_bytes']//6,log['up_bytes']//6) for j in range(6)},paid if forecast_paid else base)['sim_seconds']
                expected=sum(duration(max(s['speeds'][c] for c in g),True) for g in s['groups'])/5
                ordinary=0.;previous=0.
                for speed in sorted(set(s['speeds'].values())):
                    prob=math.comb(sum(v<=speed for v in s['speeds'].values()),6)/math.comb(30,6)
                    ordinary+=(prob-previous)*duration(speed,False);previous=prob
                rows.append({'seed':seed,'round':rnd,'true_full_variance_to_uniform':var/uniform_var,
                    'predicted_head_variance_to_uniform':pred_var/pred_uniform,'population_centered_forecast_mse_to_zero':mse,
                    'expected_actual_round_seconds':expected,'actual_variance_time_to_unpaid_uniform':var/uniform_var*expected/ordinary,
                    'uniform_variance_to_population_mean_update_norm':uniform_var/float(np.square(actual.mean(0)).sum()),
                    'group_max_speeds':[max(s['speeds'][c] for c in g) for g in s['groups']]})
                arrays[f'updates_{seed}_{rnd}']=actual;arrays[f'forecast_{seed}_{rnd}']=s['forecast'];arrays[f'groups_{seed}_{rnd}']=np.array(s['groups'])
                print(json.dumps(rows[-1]),flush=True)
            before={k:v.detach().clone() for k,v in model.state_dict().items()} if rnd in wanted else None
            result=saved_train(model,dataset,generator,protocol,**kwargs)
            if rnd in wanted:
                actual=torch.cat([(before[k]-model.state_dict()[k]).reshape(-1) for k in before]).double().numpy()
                assert np.array_equal(actual,snapshots[rnd]['updates'][ids.index(c)]);checked_updates+=1
            generators[c]=generator.get_state().clone();real_calls+=1
            return result
        def capture_controls(before,after,server,local,steps,lr):
            updated,delta=saved_controls(before,after,server,local,steps,lr)
            controls[active['client']]={k:v.detach().clone() for k,v in updated.items()}
            return updated,delta
        p.select=capture_select;sim.train_local=capture_train;sim.scaffold_controls=capture_controls
        try:result=sim.run_experiment(ROOT,cfg,data,p,cost,seed=seed,max_rounds=None,scaffold=True,server_learning_rate=1.,capture_curve=True,budget_seconds=cfg['evaluation']['budget_sim_seconds'])
        finally:sim.train_local=saved_train;sim.scaffold_controls=saved_controls
        assert result['state']['logs']==old['logs']
        assert result['state']['curve']==old['curve']
        assert all(torch.equal(v,old['model'][k]) for k,v in result['state']['model'].items())
        assert all(torch.equal(v,old['client_rng'][c]) for c,v in result['state']['client_rng'].items())
        assert result['summary']['mean_client_macro_f1']==load_json(folder/'summary.json')['mean_client_macro_f1']
        assert checked_updates==24 and file_hash(cp)==sha
        replays.append({'seed':seed,'checkpoint_sha256':sha,'exact_model_log_metric_private_rng_bridge':True,
                        'probe_updates_bitwise_equal_actual_selected_updates':checked_updates,'extra_local_probes':120})
    np.savez_compressed(raw,**arrays)
    write_json(ROOT/'agents/zzr/evidence/forecast-trajectory-diagnosis.json',{
        'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'raw_artifact_uri':raw.relative_to(ROOT).as_posix(),'raw_artifact_sha256':file_hash(raw),
        'diagnostic_deterministic_replays':3,'additional_local_probes':total_probes,'additional_probe_sgd_steps':total_probes*4,
        'new_independent_performance_seeds':0,'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu,
        'replays':replays,'rows':rows,'limitations':'Full30 next-update probes are offline-only, never passed to selection. Exact deterministic replays repeat existing open evaluations but are not new independent performance evidence. Four predeclared snapshots per seed; conditional one-step variance/time is not an accuracy or convergence bound.'})
    print('exact replays3; offline probes',total_probes)
