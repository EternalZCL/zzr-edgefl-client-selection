"""Check older control differences before using them in a noisy secant fit.

For the latest fit pair (c_n,c_{n-1}), use only c_{n-2}-c_{n-3} for the
noise proxy. Four completed visits are required; missing values stay null.
Disjoint observed endpoints do not imply independent errors along an FL
trajectory. This is a necessary calibration check, not an EIV correction.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import file_hash, load_json
from flbench.research import write_json


def main():
    configure_cpu_runtime(ROOT, 11)
    import numpy as np
    import torch
    import benchmark.simulator as sim
    from benchmark.data import load_prepared
    from baselines.uniform import UniformPolicy
    from scipy.stats import spearmanr
    from agents.zzr.test_compact_forecast import same

    output = ROOT/'agents/zzr/evidence/disjoint-control-noise-calibration.json'
    rawout = ROOT/'artifacts/zzr-diagnostics/disjoint-control-noise-v1.npz'
    if output.exists() or rawout.exists(): raise FileExistsError('Preserve original disjoint-history calibration')
    source = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    uri = Path(__file__).relative_to(ROOT).as_posix()
    assert subprocess.check_output(['git','show',source+':'+uri],cwd=ROOT) == Path(__file__).read_bytes()
    evidence = [load_json(ROOT/'agents/zzr/evidence'/name) for name in
                ['prototype-noise-floor-diagnosis.json','covariance-path-diagnosis.json',
                 'full-control-innovation-diagnosis.json','secant-control-transport-diagnosis.json']]
    for e in evidence:
        assert file_hash(ROOT/e['raw_artifact_uri']) == e['raw_artifact_sha256']
    samples, states, innovation, secant = [np.load(ROOT/e['raw_artifact_uri'],allow_pickle=False) for e in evidence]
    cfg = load_json(ROOT/'configs/benchmark/hapt_v1.json')
    cost = load_json(ROOT/'configs/system/cost_model.json')
    k,lr = cfg['training']['local_steps'],cfg['training']['initial_learning_rate']
    scale, fraction = k*lr,(k-1)/(2*k)
    assert scale == .4 and fraction == .375
    data = load_prepared(ROOT,scenario='natural_heterogeneous',evaluation_stage='development')
    ids = sorted(data.train)
    by_tensor = {x.data_ptr():c for c,(x,_) in data.train.items()}
    original_train,original_controls = sim.train_local,sim.scaffold_controls
    def flat(state):
        return torch.cat([v.detach().flatten() for v in state.values()]).double().numpy()

    rows,arrays,bridges = [],{},[]
    replay_rounds = 0;visits = 0
    start,cpu = time.perf_counter(),time.process_time()
    for index,seed in enumerate((11,22,33),1):
        folder = ROOT/'artifacts'/f'zzr-r27-phased-forecast-v1-{index:03d}'
        cp = folder/'checkpoint.pt'; cp_sha = file_hash(cp)
        old = torch.load(cp,weights_only=True,map_location='cpu')
        history = {c:[] for c in ids}; active = {}; calls = 0
        def capture(model,dataset,generator,protocol,**kwargs):
            nonlocal calls
            rnd = calls//6+1
            if rnd in (25,50,75,100) and calls%6 == 0:
                key = f'{seed}_{rnd}'
                np.testing.assert_array_equal(flat(model.state_dict()),states[f'model_{key}'])
                np.testing.assert_array_equal(flat(kwargs['server_control']),states[f'server_{key}'])
                np.testing.assert_array_equal(np.stack([history[c][-1]['control'] for c in ids]),states[f'controls_{key}'])
                np.testing.assert_array_equal(np.stack([history[c][-1]['delta'] for c in ids]),innovation[f'last_delta_{key}'])
                np.testing.assert_array_equal(np.stack([history[c][-1]['anchor'] for c in ids]),secant[f'anchor_{key}'])
                u = samples[f'full_update_samples_{key}']
                target = np.square(u-u.mean(1,keepdims=True)).sum((1,2))/7/scale**2
                controls = np.full((30,4,3526),np.nan)
                anchors = np.full_like(controls,np.nan)
                visit_rounds = np.full((30,4),-1,dtype=np.int64)
                proxy = np.full(30,np.nan); latest = np.empty(30); clients = []
                for j,c in enumerate(ids):
                    h = history[c]; tail = h[-4:]
                    for position,entry in enumerate(tail,4-len(tail)):
                        controls[j,position] = entry['control'];anchors[j,position] = entry['anchor']
                        visit_rounds[j,position] = entry['round']
                    latest[j] = .5*float(h[-1]['delta']@h[-1]['delta'])
                    available = len(h)>=4
                    if available:
                        # n=4: c2-c1 estimates noise; c4-c3 is the fit pair.
                        assert h[-4]['round'] < h[-3]['round'] < h[-2]['round'] < h[-1]['round'] < rnd
                        proxy[j] = .5*float(h[-3]['delta']@h[-3]['delta'])
                    clients.append(dict(client=c,completed_visits=len(h),available=available,
                        disjoint_half_squared_difference=float(proxy[j]) if available else None,
                        current_conditional_control_variance=float(target[j]),
                        latest_half_squared_difference=float(latest[j]),
                        noise_endpoint_rounds=[h[-4]['round'],h[-3]['round']] if available else None,
                        fit_endpoint_rounds=[h[-2]['round'],h[-1]['round']] if len(h)>=2 else None))
                eligible = np.isfinite(proxy)
                assert int(eligible.sum())>=2
                row = dict(seed=seed,round=rnd,eligible_clients=int(eligible.sum()),clients=clients,
                    proxy_sum=float(proxy[eligible].sum()),target_sum=float(target[eligible].sum()),
                    disjoint_to_noise=float(proxy[eligible].sum()/target[eligible].sum()),
                    latest_to_noise_on_same_clients=float(latest[eligible].sum()/target[eligible].sum()),
                    across_client_spearman=float(spearmanr(proxy[eligible],target[eligible]).statistic))
                rows.append(row)
                for name,a in [('controls',controls),('anchors',anchors),('visit_rounds',visit_rounds),
                               ('disjoint_noise',proxy),('current_noise_target',target)]:
                    arrays[f'{name}_{key}'] = a
                print(json.dumps({k:row[k] for k in ('seed','round','eligible_clients','disjoint_to_noise','across_client_spearman')}),flush=True)
            active.update(client=by_tensor[dataset[0].data_ptr()],round=rnd)
            answer = original_train(model,dataset,generator,protocol,**kwargs)
            calls += 1
            return answer
        def capture_controls(before,after,server,local,steps,eta):
            nonlocal visits
            updated,delta = original_controls(before,after,server,local,steps,eta)
            history[active['client']].append(dict(round=active['round'],control=flat(updated),delta=flat(delta),
                anchor=flat(before)-fraction*(flat(before)-flat(after))))
            visits += 1
            return updated,delta
        sim.train_local,sim.scaffold_controls = capture,capture_controls
        try:
            result = sim.run_experiment(ROOT,cfg,data,UniformPolicy(seed),cost,seed=seed,scaffold=True,
                max_rounds=None,budget_seconds=cfg['evaluation']['budget_sim_seconds'],capture_curve=True)
        finally:
            sim.train_local,sim.scaffold_controls = original_train,original_controls
        for name in ('model','logs','curve','server_control','client_controls','client_rng','policy'):
            assert same(result['state'][name],old[name]),name
        assert file_hash(cp)==cp_sha
        assert result['summary']['mean_client_macro_f1']==load_json(folder/'summary.json')['mean_client_macro_f1']
        replay_rounds += len(result['state']['logs'])
        bridges.append(dict(seed=seed,checkpoint_sha256=cp_sha,all_state_bridge=True,rounds=len(result['state']['logs'])))
    summary = []
    for seed in (11,22,33):
        rs = [r for r in rows if r['seed']==seed]
        summary.append(dict(seed=seed,pooled_disjoint_to_noise=sum(r['proxy_sum'] for r in rs)/sum(r['target_sum'] for r in rs),
            mean_across_client_spearman=float(np.mean([r['across_client_spearman'] for r in rs])),
            minimum_eligible_clients=min(r['eligible_clients'] for r in rs)))
    passed = (all(.5<=r['pooled_disjoint_to_noise']<=2 and r['mean_across_client_spearman']>=.5 for r in summary)
              and all(.5<=r['disjoint_to_noise']<=2 and r['eligible_clients']>=24 for r in rows))
    np.savez_compressed(rawout,**arrays)
    write_json(output,dict(pass_calibration=bool(passed),source_commit=source,source_sha256=file_hash(Path(__file__)),
        inputs=[dict(uri=e['raw_artifact_uri'],sha256=e['raw_artifact_sha256']) for e in evidence],
        raw_artifact_uri=rawout.relative_to(ROOT).as_posix(),raw_artifact_sha256=file_hash(rawout),
        rows=rows,summary=summary,bridges=bridges,selected_observations=visits,replay_real_sgd_steps=replay_rounds*24,
        new_counterfactual_local_probes=0,auxiliary_sgd_steps=0,new_independent_performance_runs=0,
        formal_feedback_cost=None,wall_seconds=time.perf_counter()-start,cpu_seconds=time.process_time()-cpu,
        gate='Fixed disjoint endpoints: latest fit(c_n,c_n-1), proxy0.5||c_n-2-c_n-3||^2, require4 completed visits. All12 states>=24/30 eligible; all12 and all3 pooled eligible-client ratios in[.5,2]; all3 mean Spearman>=.5. Unknown clients remain null. No lag/age/coefficient/phase search; pass is necessary calibration only.',
        limitations='Non-overlapping observed controls do not establish statistical independence of their errors along the shared stochastic FL trajectory. Current conditional variance is estimated with eight fixed independent draws and is not the exact variance of both past fit endpoints. Passing cannot by itself validate an errors-in-variables subtraction, Hessian estimate, or improved selector. Missing history is not zero noise; no initial zero control is treated as a completed measurement. Exact canonical replay is not an additional independent F1 sample.'))
    print(json.dumps(dict(pass_calibration=bool(passed),summary=summary,wall_seconds=time.perf_counter()-start)),flush=True)


if __name__=='__main__': main()
