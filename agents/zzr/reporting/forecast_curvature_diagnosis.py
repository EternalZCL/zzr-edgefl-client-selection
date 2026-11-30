"""Offline loss-geometry diagnostic on the frozen R26 trajectories.

Only historical selected clients supply cached diagonal head curvature. Current
full training loss is an offline evaluation, never an input to group selection.
All true next updates are reused from the previously verified 360 probes.
"""
import json, random, statistics as st, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json, file_hash
from flbench.research import write_json

if __name__ == '__main__':
    configure_cpu_runtime(ROOT, 11)
    import numpy as np
    import torch
    import benchmark.trainer as trainer
    import benchmark.simulator as sim
    from benchmark.data import load_prepared
    from agents.zzr.run_study import load_policy
    from agents.zzr.forecast_partition import partition
    output = ROOT/'agents/zzr/evidence/forecast-curvature-diagnosis.json'
    raw = ROOT/'artifacts/zzr-diagnostics/forecast-curvature-v1.npz'
    if output.exists() or raw.exists():
        raise FileExistsError('Retain original diagnostic')
    source = load_json(ROOT/'agents/zzr/evidence/forecast-trajectory-diagnosis.json')
    prior = ROOT/source['raw_artifact_uri']
    assert file_hash(prior) == source['raw_artifact_sha256']
    probe = np.load(prior, allow_pickle=False)
    saved_helper, saved_train = trainer.next_head_forecast, sim.train_local
    rows, replays, arrays = [], [], {}
    curv_calls = curv_examples = loss_calls = loss_examples = 0
    started, cpu = time.perf_counter(), time.process_time()

    def same(a, b):
        if isinstance(a, torch.Tensor): return torch.equal(a, b)
        if isinstance(a, dict): return a.keys() == b.keys() and all(same(v, b[k]) for k,v in a.items())
        return a == b

    for index, seed in enumerate((11,22,33),1):
        folder = ROOT/'artifacts'/f'zzr-r26-forecast-partition-v1-{index:03d}'
        cp = folder/'checkpoint.pt'; sha = file_hash(cp)
        old = torch.load(cp, weights_only=True, map_location='cpu')
        configuration = load_json(folder/'configuration.json')
        cfg, costs, method = (configuration[k] for k in ('protocol','costs','method'))
        data = load_prepared(ROOT, scenario='natural_heterogeneous', seed=seed)
        ids = sorted(data.train)
        by_tensor = {x.data_ptr(): c for c,(x,y) in data.train.items()}
        x_all = torch.cat([data.train[c][0] for c in ids]).double()
        y_all = torch.cat([data.train[c][1] for c in ids])
        weights = torch.cat([torch.full((len(data.train[c][1]),),1/(30*len(data.train[c][1])),dtype=torch.float64) for c in ids])
        policy = load_policy(ROOT, method, seed)
        saved_select = policy.select
        cache, snapshots = {}, {}
        real_calls = 0

        def capture_helper(reference, current, dataset, generator, protocol, server, local):
            global curv_calls, curv_examples
            before = generator.get_state().clone(); global_before = torch.random.get_rng_state().clone()
            clone = torch.Generator(); clone.set_state(before)
            ix = torch.cat([torch.randint(len(dataset[1]),(16,),generator=clone) for _ in range(4)])
            with torch.no_grad():
                hidden = torch.relu(torch.nn.functional.linear(dataset[0][ix],reference['0.weight'],reference['0.bias']))
                prob = torch.softmax(torch.nn.functional.linear(hidden,reference['2.weight'],reference['2.bias']),1)
                diagonal = prob*(1-prob)
                value = torch.cat([(diagonal.T@hidden.square()/64).reshape(-1),diagonal.mean(0)]).double().numpy()
            assert value.shape == (390,) and np.isfinite(value).all() and (value>=0).all()
            cache[by_tensor[dataset[0].data_ptr()]] = value
            curv_calls += 1; curv_examples += len(ix)
            answer = saved_helper(reference,current,dataset,generator,protocol,server,local)
            assert torch.equal(before,generator.get_state()) and torch.equal(global_before,torch.random.get_rng_state())
            return answer

        def capture_select(clients, budget, history, num_clients=6):
            rnd = real_calls//6+1
            if rnd in (25,50,75,100):
                assert set(cache) == set(ids)
                order = list(ids); clone = random.Random(); clone.setstate(policy._rng.getstate()); clone.shuffle(order)
                vectors = policy.cache[[policy.rows[c] for c in order]].double().numpy()
                expected_forecast = probe[f'forecast_{seed}_{rnd}']
                assert np.array_equal(policy.cache[[policy.rows[c] for c in ids]].double().numpy(),expected_forecast)
                speeds = {c.client_id:c.compute_time_multiplier for c in clients}
                h = np.mean([cache[c] for c in ids],axis=0)
                groups = {}
                for name,z in [('euclidean',vectors),('curvature',vectors*np.sqrt(h))]:
                    gs, stats = partition(z,[speeds[c] for c in order],intercept=policy.reference_time_intercept,slope=policy.reference_time_slope)
                    groups[name] = [[order[i] for i in g] for g in gs]
                    assert sorted(c for g in groups[name] for c in g) == ids
                assert np.array_equal(np.array(groups['euclidean']),probe[f'groups_{seed}_{rnd}'])
                snapshots[rnd] = {'groups':groups,'speeds':speeds,'diagonal':h}
            return saved_select(clients,budget,history,num_clients)

        def evaluate(state, update):
            global loss_calls, loss_examples
            offset = 0; changed = {}
            for key, value in state.items():
                size = value.numel()
                changed[key] = value.detach().double()-torch.from_numpy(update[offset:offset+size]).reshape(value.shape)
                offset += size
            assert offset == 3526
            with torch.no_grad():
                hidden = torch.relu(torch.nn.functional.linear(x_all,changed['0.weight'],changed['0.bias']))
                logits = torch.nn.functional.linear(hidden,changed['2.weight'],changed['2.bias'])
                loss = float((torch.nn.functional.cross_entropy(logits,y_all,reduction='none')*weights).sum())
            loss_calls += 1; loss_examples += len(y_all)
            return loss

        def capture_train(model, dataset, generator, protocol, **kwargs):
            global real_calls
            rnd = real_calls//6+1
            if rnd in snapshots and real_calls%6 == 0:
                s = snapshots[rnd]; actual = probe[f'updates_{seed}_{rnd}']
                before = model.state_dict(); ref_loss = evaluate(before,actual.mean(0))
                metrics = {}
                for name,groups in s['groups'].items():
                    losses = [evaluate(before,actual[[ids.index(c) for c in g]].mean(0)) for g in groups]
                    mean_max_speed = st.mean(max(s['speeds'][c] for c in g) for g in groups)
                    # Existing fee is a favorable lower bound for any extra curvature work.
                    prior_row = next(r for r in source['rows'] if r['seed']==seed and r['round']==rnd)
                    prior_max = st.mean(prior_row['group_max_speeds'])
                    slope = 4*costs['scaffold_train_step_seconds']+method['selector_config']['local_cost_units']*costs['selector_seconds']['oort']
                    seconds = prior_row['expected_actual_round_seconds']+(mean_max_speed-prior_max)*slope
                    excess = st.mean(losses)-ref_loss
                    metrics[name] = {'cohort_training_losses':losses,'expected_training_loss':st.mean(losses),
                        'excess_over_full_population_update':excess,'expected_seconds_at_old_fee':seconds,
                        'excess_times_seconds':excess*seconds,'mean_max_speed':mean_max_speed}
                den = metrics['euclidean']['excess_times_seconds']
                ratio = metrics['curvature']['excess_times_seconds']/den if den>0 else None
                rows.append({'seed':seed,'round':rnd,'full_population_update_training_loss':ref_loss,'metrics':metrics,
                    'curvature_to_euclidean_excess_time':ratio})
                arrays[f'diagonal_{seed}_{rnd}'] = s['diagonal']
                arrays[f'groups_{seed}_{rnd}'] = np.array(s['groups']['curvature'])
                print(json.dumps({'seed':seed,'round':rnd,'ratio':ratio}),flush=True)
            answer = saved_train(model,dataset,generator,protocol,**kwargs)
            real_calls += 1
            return answer

        trainer.next_head_forecast = capture_helper; sim.train_local = capture_train; policy.select = capture_select
        try:
            result = sim.run_experiment(ROOT,cfg,data,policy,costs,seed=seed,scaffold=True,server_learning_rate=1.,max_rounds=None,
                capture_curve=True,budget_seconds=cfg['evaluation']['budget_sim_seconds'])
        finally:
            trainer.next_head_forecast = saved_helper; sim.train_local = saved_train
        state = result['state']
        for key in ('model','logs','curve','server_control','client_controls','client_rng','policy'):
            assert same(state[key],old[key]),key
        assert result['summary']['mean_client_macro_f1'] == load_json(folder/'summary.json')['mean_client_macro_f1']
        assert sha == file_hash(cp)
        replays.append({'seed':seed,'checkpoint_sha256':sha,'complete_state_bridge':True,'rounds':len(old['logs'])})
    summary = []
    for seed in (11,22,33):
        group = [r for r in rows if r['seed']==seed]
        values = {m:sum(r['metrics'][m]['excess_times_seconds'] for r in group) for m in ('euclidean','curvature')}
        summary.append({'seed':seed,'pooled_ratio':values['curvature']/values['euclidean'] if values['euclidean']>0 else None,
            'snapshot_wins':sum(r['curvature_to_euclidean_excess_time'] is not None and r['curvature_to_euclidean_excess_time']<1 for r in group)})
    passed = all(r['metrics'][m]['excess_over_full_population_update']>0 for r in rows for m in ('euclidean','curvature')) and all(r['pooled_ratio'] is not None and r['pooled_ratio']<=.9 for r in summary) and sum(r['snapshot_wins'] for r in summary)>=9
    np.savez_compressed(raw,**arrays)
    write_json(output,{'pass':bool(passed),'rows':rows,'summary':summary,'replays':replays,
        'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'raw_input_uri':prior.relative_to(ROOT).as_posix(),'raw_input_sha256':file_hash(prior),
        'raw_artifact_uri':raw.relative_to(ROOT).as_posix(),'raw_artifact_sha256':file_hash(raw),
        'extra_curvature_inferences':curv_calls,'extra_curvature_forward_examples':curv_examples,
        'extra_full_training_loss_evaluations':loss_calls,'extra_loss_forward_examples':loss_examples,
        'new_local_sgd_probes':0,'new_sgd_probe_steps':0,'new_independent_performance_runs':0,
        'wall_seconds':time.perf_counter()-started,'cpu_seconds':time.process_time()-cpu,
        'gate':'All3 pooled expected training-loss-excess times old-fee duration ratios <=.9; >=9/12 snapshots improve; all excess terms positive. Same N30/k6 partition algorithm/reference weights; only fixed diagonal geometry changes. No dimension/phase grid.',
        'limitations':'Offline complete training loss in float64 is evaluation only. Historical diagonal softmax-head Hessian ignores off-diagonal/full-network curvature and is estimated from next64 samples at old selected-client model. Exact five-cohort conditional expectations reuse old true next updates; no candidate trajectory or F1 evidence. Existing fees are optimistic lower bounds; if supported, new real local/vector/server/serialization fees and new protocol bridges are mandatory.'})
    print(json.dumps({'pass':bool(passed),'summary':summary,'loss_forward_examples':loss_examples,'curvature_forward_examples':curv_examples}),flush=True)
