"""Uniform pool12 then a balanced split and fair complementary choice.

Each pool member has conditional inclusion1/2 regardless of how its two halves
are constructed. Uniform pool inclusion12/30 therefore gives marginal1/5.
Evaluate BOTH complementary updates exactly for each MC pool.
"""
import itertools, json, statistics as st, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json, file_hash
from flbench.research import write_json

if __name__ == '__main__':
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    output = ROOT/'agents/zzr/evidence/forecast-complement-pool-diagnosis.json'
    raw = ROOT/'artifacts/zzr-diagnostics/forecast-complement-pool-v1.npz'
    if output.exists() or raw.exists(): raise FileExistsError('Retain original diagnosis')
    source = load_json(ROOT/'agents/zzr/evidence/forecast-trajectory-diagnosis.json')
    prior = ROOT/source['raw_artifact_uri']
    assert file_hash(prior) == source['raw_artifact_sha256']
    data = np.load(prior,allow_pickle=False)
    # Choose the half containing pool index0; its complement represents the same split.
    halves = np.array([(0,)+x for x in itertools.combinations(range(1,12),5)])
    complements = np.array([[i for i in range(12) if i not in h] for h in halves])
    membership = np.full((len(halves),12),-1/12)
    membership[np.arange(len(halves))[:,None],halves] += 1/6
    assert len(halves) == 462 and np.allclose(membership.sum(1),0)
    # Independent scalar formula check, including completely tied forecasts.
    toy = np.random.default_rng(130).normal(size=(12,7))
    scores = ((membership@(toy@toy.T))*membership).sum(1)
    direct = np.array([np.square(toy[h].mean(0)-toy.mean(0)).sum() for h in halves])
    assert np.allclose(scores,direct,rtol=1e-12,atol=1e-12)
    assert all(set(a).isdisjoint(b) and sorted(list(a)+list(b))==list(range(12)) for a,b in zip(halves,complements))
    rows, arrays = [], {}
    for index,seed in enumerate((11,22,33),1):
        folder = ROOT/'artifacts'/f'zzr-r26-forecast-partition-v1-{index:03d}'
        config = load_json(folder/'configuration.json'); costs = config['costs']; q = costs['selector_seconds']['oort']
        recorded = load_json(folder/'summary.json')['speed_multipliers']
        ids = sorted(int(c) for c in recorded); speeds = np.array([recorded[str(c)] for c in ids])
        slope = 4*costs['scaffold_train_step_seconds']+19*q
        for rnd in (25,50,75,100):
            f = data[f'forecast_{seed}_{rnd}']; u = data[f'updates_{seed}_{rnd}']; target = u.mean(0); z = u-target
            original = next(r for r in source['rows'] if r['seed']==seed and r['round']==rnd)
            intercept355 = original['expected_actual_round_seconds']-slope*st.mean(original['group_max_speeds'])
            intercept233 = intercept355-(355-233)*q
            uniform_mse = .8/6*float(np.square(z).sum())/29
            baseline_time = original['expected_actual_round_seconds']*original['true_full_variance_to_uniform']/original['actual_variance_time_to_unpaid_uniform']
            groups = [[ids.index(int(c)) for c in g] for g in data[f'groups_{seed}_{rnd}']]
            joint_mse = st.mean(float(np.square(z[g].mean(0)).sum()) for g in groups)
            joint_objective = joint_mse*original['expected_actual_round_seconds']
            rng = np.random.default_rng(2026113000+100*seed+rnd)
            splits, errors, durations, random_errors = [], [], [], []
            for _ in range(512):
                pool = rng.choice(30,size=12,replace=False)
                gram = f[pool]@f[pool].T
                score = ((membership@gram)*membership).sum(1)
                best = int(np.argmin(score)); a,b = pool[halves[best]],pool[complements[best]]
                splits.append([a,b])
                ua,ub = u[a].mean(0),u[b].mean(0)
                assert np.allclose((ua+ub)/2,u[pool].mean(0),rtol=1e-12,atol=1e-12)
                errors.append(float((np.square(ua-target).sum()+np.square(ub-target).sum())/2))
                durations.append(intercept233+slope*(float(speeds[a].max())+float(speeds[b].max()))/2)
                ra,rb = u[pool[:6]].mean(0),u[pool[6:]].mean(0)
                random_errors.append(float((np.square(ra-target).sum()+np.square(rb-target).sum())/2))
            errors,durations = np.array(errors),np.array(durations)
            mse,seconds = float(errors.mean()),float(durations.mean()); objective = mse*seconds
            influence = seconds*(errors-mse)+mse*(durations-seconds)
            se = float(influence.std(ddof=1)/np.sqrt(512))
            rows.append({'seed':seed,'round':rnd,'full_update_mse':mse,'random_split_mse':st.mean(random_errors),
                'expected_seconds_at_provisional233':seconds,'mse_times_seconds':objective,'approx_mc_se_objective':se,
                'uniform_objective':uniform_mse*baseline_time,'joint_objective':joint_objective,
                'to_unpaid_uniform':objective/(uniform_mse*baseline_time),'to_paid_joint':objective/joint_objective,
                'same355_fee_to_paid_joint':mse*(seconds+(355-233)*q)/joint_objective,
                'uniform_pool_marginal':.4,'conditional_half_marginal':.5,'overall_client_marginal':.2})
            arrays[f'splits_{seed}_{rnd}'] = np.array(splits)
            arrays[f'errors_{seed}_{rnd}'] = errors; arrays[f'durations233_{seed}_{rnd}'] = durations
            print(json.dumps({k:rows[-1][k] for k in ('seed','round','to_unpaid_uniform','to_paid_joint','same355_fee_to_paid_joint')}),flush=True)
    summary = []
    for seed in (11,22,33):
        group = [r for r in rows if r['seed']==seed]
        value = sum(r['mse_times_seconds'] for r in group); se = sum(r['approx_mc_se_objective']**2 for r in group)**.5
        uniform,joint = (sum(r[key] for r in group) for key in ('uniform_objective','joint_objective'))
        summary.append({'seed':seed,'to_unpaid_uniform':value/uniform,'to_paid_joint':value/joint,
            'mc_upper95_to_unpaid_uniform':(value+1.96*se)/uniform,
            'same355_fee_to_paid_joint':sum(r['mse_times_seconds']+r['full_update_mse']*(355-233)*q for r in group)/joint})
    passed = all(r['mc_upper95_to_unpaid_uniform']<=.8 and r['to_paid_joint']<=.95 for r in summary) and st.mean(r['to_unpaid_uniform'] for r in summary)<=.65
    np.savez_compressed(raw,**arrays)
    write_json(output,{'pass':bool(passed),'rows':rows,'summary':summary,
        'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'raw_input_uri':prior.relative_to(ROOT).as_posix(),'raw_input_sha256':file_hash(prior),
        'raw_artifact_uri':raw.relative_to(ROOT).as_posix(),'raw_artifact_sha256':file_hash(raw),
        'pool_draws':6144,'examined_splits':6144*462,'complementary_cohort_evaluations':12288,
        'new_local_probes':0,'new_training_inference':0,'new_open_inference':0,'new_independent_performance_runs':0,
        'exact_complement_marginal_identity_checked':True,'subset_gram_formula_checked':True,
        'gate':'All3 upper95 MC pooled MSE*time unpaid-uniform ratios<=.8; all3 point paid-joint ratios<=.95; mean unpaid ratio<=.65. Fixed pool12 and512 draws. Provisional233/local19 fees must be measured and both stay as floors; actual-fee gate repeated before formal F1.',
        'limitations':'Current full updates are offline evaluation only. Complementarity is exactly unbiased conditional on a pool; uniform pool gives unconditional per-round1/5 even when forecast history is adaptive. MC pools are not FL seeds. Fixed old fee is an optimistic lower bound, not measurement. No temporal/phase or pool-size tuning and no claimed F1 benefit.'})
    print(json.dumps({'pass':bool(passed),'summary':summary}),flush=True)
