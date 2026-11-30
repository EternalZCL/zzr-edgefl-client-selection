"""Fixed pool12 mean matching: quantify full-update error AND selection bias.

Enumerate all924 six-subsets of each independently sampled twelve-pool, using
only old paid head forecasts. Full next updates are offline evaluation only.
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
    output = ROOT/'agents/zzr/evidence/forecast-mean-matching-diagnosis.json'
    raw = ROOT/'artifacts/zzr-diagnostics/forecast-mean-matching-v1.npz'
    if output.exists() or raw.exists(): raise FileExistsError('Retain original diagnosis')
    source = load_json(ROOT/'agents/zzr/evidence/forecast-trajectory-diagnosis.json')
    prior = ROOT/source['raw_artifact_uri']
    assert file_hash(prior) == source['raw_artifact_sha256']
    data = np.load(prior,allow_pickle=False)
    subsets = np.array(list(itertools.combinations(range(12),6)))
    membership = np.zeros((len(subsets),12))
    membership[np.arange(len(subsets))[:,None],subsets] = 1/6
    assert len(subsets) == 924
    rows, arrays = [], {}
    for index,seed in enumerate((11,22,33),1):
        folder = ROOT/'artifacts'/f'zzr-r26-forecast-partition-v1-{index:03d}'
        config = load_json(folder/'configuration.json'); costs = config['costs']
        # Reuse already recorded metadata; no new dataset load or model inference.
        recorded = load_json(folder/'summary.json')['speed_multipliers']
        ids = sorted(int(c) for c in recorded)
        speeds = np.array([recorded[str(c)] for c in ids])
        slope = 4*costs['scaffold_train_step_seconds']+config['method']['selector_config']['local_cost_units']*costs['selector_seconds']['oort']
        for rnd in (25,50,75,100):
            f = data[f'forecast_{seed}_{rnd}']; f = f-f.mean(0)
            u = data[f'updates_{seed}_{rnd}']; target = u.mean(0); z = u-target
            original = next(r for r in source['rows'] if r['seed']==seed and r['round']==rnd)
            intercept = original['expected_actual_round_seconds']-slope*st.mean(original['group_max_speeds'])
            uniform_mse = .8/6*float(np.square(z).sum())/29
            baseline_time = original['expected_actual_round_seconds']*original['true_full_variance_to_uniform']/original['actual_variance_time_to_unpaid_uniform']
            groups = [[ids.index(int(c)) for c in g] for g in data[f'groups_{seed}_{rnd}']]
            joint_mse = st.mean(float(np.square(z[g].mean(0)).sum()) for g in groups)
            joint_objective = joint_mse*original['expected_actual_round_seconds']
            rng = np.random.default_rng(2026113000+100*seed+rnd)
            selected, errors, durations, updates = [], [], [], []
            for _ in range(512):
                pool = rng.choice(30,size=12,replace=False)
                gram = f[pool]@f[pool].T
                scores = ((membership@gram)*membership).sum(1)
                chosen = pool[subsets[int(np.argmin(scores))]]
                selected.append(chosen)
                mean = u[chosen].mean(0); updates.append(mean)
                errors.append(float(np.square(mean-target).sum()))
                durations.append(intercept+slope*float(speeds[chosen].max()))
            a = np.array(updates); errors = np.array(errors); durations = np.array(durations)
            mse, seconds = float(errors.mean()),float(durations.mean())
            objective = mse*seconds
            influence = seconds*(errors-mse)+mse*(durations-seconds)
            se = float(influence.std(ddof=1)/np.sqrt(len(errors)))
            mean = a.mean(0)
            bias_squared = float(np.square(mean-target).sum())
            variance = float(np.square(a-mean).sum()/(len(a)-1))
            rows.append({'seed':seed,'round':rnd,'pool_draws':512,'candidate_subset_count':924,
                'full_update_mse':mse,'expected_seconds_at_old_fee':seconds,'mse_times_seconds':objective,
                'approx_mc_se_objective':se,'uniform_objective':uniform_mse*baseline_time,'joint_objective':joint_objective,
                'to_unpaid_uniform':objective/(uniform_mse*baseline_time),'to_paid_joint':objective/joint_objective,
                'conditional_mean_update_cosine':float(mean@target/(np.linalg.norm(mean)*np.linalg.norm(target))),
                'conditional_mean_update_norm_ratio':float(np.linalg.norm(mean)/np.linalg.norm(target)),
                'raw_squared_bias':bias_squared,'mc_corrected_squared_bias':bias_squared-variance/len(a),
                'between_pool_update_variance':variance,'selection_counts':np.bincount(np.array(selected).reshape(-1),minlength=30).tolist()})
            arrays[f'selected_{seed}_{rnd}'] = np.array(selected)
            arrays[f'errors_{seed}_{rnd}'] = errors
            arrays[f'durations_{seed}_{rnd}'] = durations
            print(json.dumps({k:rows[-1][k] for k in ('seed','round','to_unpaid_uniform','to_paid_joint','conditional_mean_update_cosine')}),flush=True)
    summary = []
    for seed in (11,22,33):
        group = [r for r in rows if r['seed']==seed]
        value = sum(r['mse_times_seconds'] for r in group)
        se = sum(r['approx_mc_se_objective']**2 for r in group)**.5
        uniform = sum(r['uniform_objective'] for r in group)
        joint = sum(r['joint_objective'] for r in group)
        summary.append({'seed':seed,'to_unpaid_uniform':value/uniform,'to_paid_joint':value/joint,
            'mc_upper95_to_unpaid_uniform':(value+1.96*se)/uniform})
    passed = all(r['mc_upper95_to_unpaid_uniform']<=.8 and r['to_paid_joint']<=.9 for r in summary) and st.mean(r['to_unpaid_uniform'] for r in summary)<=.6 and all(r['conditional_mean_update_cosine']>=.95 for r in rows)
    np.savez_compressed(raw,**arrays)
    write_json(output,{'pass':bool(passed),'rows':rows,'summary':summary,
        'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'raw_input_uri':prior.relative_to(ROOT).as_posix(),'raw_input_sha256':file_hash(prior),
        'raw_artifact_uri':raw.relative_to(ROOT).as_posix(),'raw_artifact_sha256':file_hash(raw),
        'pool_draws':6144,'evaluated_forecast_subsets':6144*924,'new_local_probes':0,'new_training_inference':0,
        'new_open_inference':0,'new_independent_performance_runs':0,
        'gate':'Each seed pooled MSE*time upper95 MC ratio to unpaid uniform<=.8 and point ratio to paid R26joint<=.9; three-seed mean unpaid ratio<=.6; every snapshot mean full-update cosine>=.95. Fixed512 pools and all924 six-subsets; no pool/phase/weight search.',
        'limitations':'Biased selection; all full-update errors include conditional bias, which is reported rather than assumed zero. Historical head forecasts are the only selection input. Existing355/19 fees are provisional optimistic bounds and a future charge floor, not new measurement. Monte Carlo pools are not independent FL runs. This diagnostic cannot establish Macro-F1 improvement.'})
    print(json.dumps({'pass':bool(passed),'summary':summary}),flush=True)
