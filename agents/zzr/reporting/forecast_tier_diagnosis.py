"""Fixed-state next-update diagnosis, not candidate performance or free queries.

At each R25 primary terminal state, compare global forecast pairs and pairs
within physical speed tiers. Enumerate their cohort distributions exactly.
Probe all 30 next local updates only offline, using copies of private RNGs.
"""
import itertools,json,math,sys,time,subprocess
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json,file_hash
from flbench.research import write_json


def pair_cohorts(vectors,groups):
    import numpy as np
    from agents.zzr.antithetic_policy import Policy
    cohorts=[];weights=[]
    for group in groups:
        z=vectors[group];z=z-z.mean(0)
        pairs=Policy.pair_indices(z)
        choices=list(itertools.combinations(range(len(pairs)),3))
        for choice in choices:
            cohorts.append([group[i] for p in choice for i in pairs[p]])
            weights.append(len(group)/len(vectors)/len(choices))
    return np.asarray(cohorts),np.asarray(weights)


if __name__=='__main__':
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    import torch
    from benchmark.data import load_prepared
    from benchmark.model import build_model
    from benchmark.trainer import train_local
    from benchmark.accounting import measure_round_cost
    raw=ROOT/'artifacts/zzr-diagnostics/forecast-tier-v1.npz'
    if raw.exists():raise FileExistsError('Keep previous diagnostic')
    cfg=load_json(ROOT/'configs/benchmark/hapt_v1.json');original=load_json(ROOT/'configs/system/cost_model.json')
    arrays={};rows=[];calls=0;start=time.perf_counter();cpu=time.process_time()
    for index,seed in enumerate((11,22,33),7):
        folder=ROOT/'artifacts'/f'zzr-r25-head-forecast-v1-{index:03d}';cp=folder/'checkpoint.pt';sha=file_hash(cp)
        state=torch.load(cp,weights_only=True,map_location='cpu');summary=load_json(folder/'summary.json')
        data=load_prepared(ROOT,scenario='natural_heterogeneous',seed=seed);ids=sorted(data.train);model=build_model(cfg)
        forecast=state['policy']['cache'][[state['policy']['rows'][c] for c in ids]].double().numpy()
        observed=[]
        for c in ids:
            model.load_state_dict(state['model']);generator=torch.Generator();generator.set_state(state['client_rng'][c])
            report=train_local(model,data.train[c],generator,cfg,server_control=state['server_control'],client_control=state['client_controls'][c])
            assert report['steps']==4;calls+=1
            observed.append(torch.cat([(state['model'][k]-model.state_dict()[k]).reshape(-1) for k in state['model']]).double().numpy())
        actual=np.stack(observed);centered=actual-actual.mean(0);gram=centered@centered.T
        uniform_var=float(.8/6*np.square(centered).sum()/29)
        speeds=np.array([summary['speed_multipliers'][str(c)] for c in ids]);tiers=[np.flatnonzero(speeds==s).tolist() for s in sorted(set(speeds))]
        baseline=torch.load(ROOT/'artifacts'/f'zzr-r25-head-forecast-v1-{index-6:03d}'/'checkpoint.pt',weights_only=True,map_location='cpu')
        base_cost=dict(original);base_cost['reference_train_step_seconds']=original['scaffold_train_step_seconds']
        base_cost['server_round_seconds']+=original['scaffold_server_extra_seconds']
        paid=dict(base_cost);q=original['selector_seconds']['oort'];paid['server_round_seconds']+=233*q;paid['reference_local_extra_seconds']=19*q
        base_cost['server_round_seconds']+=original['selector_seconds']['uniform']
        def duration(tier,paid_forecast):
            log=(state if paid_forecast else baseline)['logs'][0]
            clients=[SimpleNamespace(client_id=j,compute_time_multiplier=float(tier)) for j in range(6)]
            return measure_round_cost(cfg,clients,{j:(log['down_bytes']//6,log['up_bytes']//6) for j in range(6)},paid if paid_forecast else base_cost)['sim_seconds']
        base_time=0.;previous=0.
        for speed in sorted(set(speeds)):
            cumulative=math.comb(int((speeds<=speed).sum()),6)/math.comb(30,6)
            base_time+=(cumulative-previous)*duration(speed,False);previous=cumulative
        metrics={}
        for name,groups in [('global_pairs',[list(range(30))]),('tier_pairs',tiers)]:
            cohorts,weights=pair_cohorts(forecast,groups)
            inclusion=np.zeros(30)
            for selected,w in zip(cohorts,weights):inclusion[selected]+=w
            assert np.allclose(inclusion,.2,atol=1e-14) and abs(weights.sum()-1)<1e-14
            var=float(sum(w*gram[np.ix_(s,s)].sum()/36 for s,w in zip(cohorts,weights)))
            expected=float(sum(w*duration(speeds[s].max(),True) for s,w in zip(cohorts,weights)))
            metrics[name]={'n_cohorts':len(cohorts),'true_next_update_variance_to_uniform':var/uniform_var,
                'expected_round_seconds':expected,'time_to_unpaid_uniform':expected/base_time,
                'variance_times_time_to_unpaid_uniform':var/uniform_var*expected/base_time,
                'conditional_inclusion_max_error':float(abs(inclusion-.2).max())}
        # Analytic simple tier sampling control; every tier has 10 clients.
        joint=np.eye(30)*.2
        for g in tiers:
            for i in g:
                for j in g:
                    if i!=j:joint[i,j]=1/9
        var=float((joint*gram).sum()/36);time_tier=sum(duration(speeds[g[0]],True)/3 for g in tiers)
        metrics['tier_uniform_same_fee']={'true_next_update_variance_to_uniform':var/uniform_var,
            'expected_round_seconds':time_tier,'variance_times_time_to_unpaid_uniform':var/uniform_var*time_tier/base_time}
        rows.append({'seed':seed,'checkpoint_sha256':sha,'canonical_expected_round_seconds':base_time,'metrics':metrics})
        arrays[f'forecast_{seed}']=forecast;arrays[f'true_next_update_{seed}']=actual;arrays[f'speeds_{seed}']=speeds
        assert file_hash(cp)==sha
        print(json.dumps(rows[-1]),flush=True)
    ratios=[r['metrics']['tier_pairs']['variance_times_time_to_unpaid_uniform'] for r in rows]
    passed=all(x<1 for x in ratios) and np.mean(ratios)<.9 and all(r['metrics']['tier_pairs']['variance_times_time_to_unpaid_uniform']<r['metrics']['global_pairs']['variance_times_time_to_unpaid_uniform'] for r in rows)
    np.savez_compressed(raw,**arrays)
    out={'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'kind':'offline_fixed_terminal_state_next_update_and_expected_cost','pass':bool(passed),
        'gate':'Tier forecast pairs: variance*time versus unpaid canonical uniform <1 in each state, mean<.9, and lower than global pairs in all3. No F1 or independent data claim.',
        'formal_performance_runs_added':0,'additional_local_calls':calls,'additional_sgd_steps':calls*4,
        'raw_artifact_uri':raw.relative_to(ROOT).as_posix(),'raw_artifact_sha256':file_hash(raw),
        'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu,'rows':rows,
        'limitations':'Only primary R25 terminal states; next minibatches deterministic conditional on private RNG. Full30 update probes are offline and cannot enter online policy. Variance*time is a one-step efficiency proxy, not convergence or F1. Tier candidate reuses old fee provisionally; any implemented new policy must undergo full fresh overhead profiling before performance runs.'}
    write_json(ROOT/'agents/zzr/evidence/forecast-tier-diagnosis.json',out);print('gate',passed)
