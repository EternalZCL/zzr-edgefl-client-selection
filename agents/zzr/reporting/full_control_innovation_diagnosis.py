"""Test the fixed -1/2 previous control innovation in all3526 coordinates.

The older six-bias, actual-next-visit diagnostic remains failed. This asks
about the population conditional update means at twelve fixed states using
the existing independent eight-stream samples, not new performance seeds.
"""
import json
import math
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json, file_hash
from flbench.research import write_json


def main():
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    import torch
    import benchmark.simulator as sim
    from benchmark.data import load_prepared
    from baselines.uniform import UniformPolicy
    from agents.zzr.test_compact_forecast import same
    output = ROOT/'agents/zzr/evidence/full-control-innovation-diagnosis.json'
    rawout = ROOT/'artifacts/zzr-diagnostics/full-control-innovation-v1.npz'
    if output.exists() or rawout.exists(): raise FileExistsError('Preserve original diagnosis')
    source = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    script = Path(__file__).relative_to(ROOT).as_posix()
    assert subprocess.check_output(['git','show',source+':'+script],cwd=ROOT)==Path(__file__).read_bytes()
    evidence = [load_json(ROOT/'agents/zzr/evidence'/name) for name in
        ['prototype-noise-floor-diagnosis.json','covariance-path-diagnosis.json']]
    for e in evidence: assert file_hash(ROOT/e['raw_artifact_uri'])==e['raw_artifact_sha256']
    noise, frozen = [np.load(ROOT/e['raw_artifact_uri'],allow_pickle=False) for e in evidence]
    cfg = load_json(ROOT/'configs/benchmark/hapt_v1.json')
    cost = load_json(ROOT/'configs/system/cost_model.json')
    scale = cfg['training']['local_steps']*cfg['training']['initial_learning_rate']
    assert scale==.4
    data = load_prepared(ROOT,scenario='natural_heterogeneous',evaluation_stage='development')
    ids = sorted(data.train)
    by_tensor = {x.data_ptr():c for c,(x,y) in data.train.items()}
    original_train, original_controls = sim.train_local, sim.scaffold_controls
    def flat(state): return torch.cat([v.detach().reshape(-1) for v in state.values()]).double().numpy()
    rows, arrays, bridges = [], {}, []
    start,cpu = time.perf_counter(),time.process_time()
    visits, replayed_rounds = 0,0
    for index,seed in enumerate((11,22,33),1):
        folder = ROOT/'artifacts'/f'zzr-r27-phased-forecast-v1-{index:03d}'
        cp = folder/'checkpoint.pt'; sha = file_hash(cp)
        old = torch.load(cp,weights_only=True,map_location='cpu')
        history, controls, last_round, active = {}, {}, {}, {}
        calls = 0
        def capture(model,dataset,generator,protocol,**kwargs):
            nonlocal calls
            rnd = calls//6+1
            if rnd in (25,50,75,100) and calls%6==0:
                key = f'{seed}_{rnd}'
                assert sorted(history)==ids and sorted(controls)==ids
                np.testing.assert_array_equal(flat(model.state_dict()),frozen[f'model_{key}'])
                np.testing.assert_array_equal(flat(kwargs['server_control']),frozen[f'server_{key}'])
                current = np.stack([controls[c] for c in ids])
                np.testing.assert_array_equal(current,frozen[f'controls_{key}'])
                previous = np.stack([history[c] for c in ids])
                # Current server contribution is common to all clients and is
                # removed by centering; no current unselected gradient is read.
                full = -.5*scale*previous
                head = np.zeros_like(full); head[:,-390:] = full[:,-390:]
                bias = np.zeros_like(full); bias[:,-6:] = full[:,-6:]
                draws = noise[f'full_update_samples_{key}']
                mean = draws.mean(1); target = mean-mean.mean(0)
                zero = float(np.square(target).sum(1).mean())
                within = float(np.square(draws-mean[:,None,:]).sum()/(30*7))
                mc_noise = 29/30*within/8
                metrics = {}
                for name,p in [('full',full),('head390_ablation',head),('bias6_ablation',bias),('negative_control_reference',-scale*current)]:
                    centered = p-p.mean(0)
                    mse = float(np.square(centered-target).sum(1).mean())
                    difference = zero-mse
                    influence = 2/30*np.sum((draws-mean[:,None,:])*centered[:,None,:],axis=2)
                    se = math.sqrt(float(influence.var(1,ddof=1).sum()/8))
                    # An independent deletion check verifies the linear MSE
                    # difference and the MC-only influence expression.
                    reduced = mean.copy(); reduced[0] = draws[0,1:].mean(0)
                    reduced -= reduced.mean(0)
                    reduced_difference = float(np.square(reduced).sum(1).mean()-np.square(centered-reduced).sum(1).mean())
                    assert abs(reduced_difference-(difference-influence[0,0]/7))<1e-12
                    metrics[name] = {'observed_centered_mse':mse,'mse_to_observed_zero':mse/zero,
                        'mc_corrected_mse':mse-mc_noise,'zero_minus_prediction_mse':difference,
                        'mc_only_standard_error_of_difference':se}
                rows.append({'seed':seed,'round':rnd,'zero_observed_mse':zero,'mc_noise':mc_noise,
                    'zero_mc_corrected_mse':zero-mc_noise,'metrics':metrics,
                    'ages':[rnd-last_round[c] for c in ids]})
                arrays[f'last_delta_{key}'] = previous
                arrays[f'full_prediction_{key}'] = full
                arrays[f'current_control_{key}'] = current
                print(json.dumps({'seed':seed,'round':rnd,'full_mse_zero':metrics['full']['mse_to_observed_zero'],
                    'head_ablation_mse_zero':metrics['head390_ablation']['mse_to_observed_zero']}),flush=True)
            active.update(client=by_tensor[dataset[0].data_ptr()],round=rnd)
            result = original_train(model,dataset,generator,protocol,**kwargs)
            calls += 1
            return result
        def capture_controls(before,after,server,local,steps,lr):
            nonlocal visits
            updated,delta = original_controls(before,after,server,local,steps,lr)
            c = active['client']
            history[c] = flat(delta); controls[c] = flat(updated); last_round[c] = active['round']
            visits += 1
            return updated,delta
        sim.train_local,sim.scaffold_controls = capture,capture_controls
        try:
            result = sim.run_experiment(ROOT,cfg,data,UniformPolicy(seed),cost,seed=seed,scaffold=True,
                max_rounds=None,budget_seconds=cfg['evaluation']['budget_sim_seconds'],capture_curve=True)
        finally:
            sim.train_local,sim.scaffold_controls = original_train,original_controls
        for key in ['model','logs','curve','server_control','client_controls','client_rng','policy']:
            assert same(result['state'][key],old[key]),key
        assert file_hash(cp)==sha and result['summary']['mean_client_macro_f1']==load_json(folder/'summary.json')['mean_client_macro_f1']
        replayed_rounds += len(result['state']['logs'])
        bridges.append({'seed':seed,'checkpoint_sha256':sha,'all_state_bridge':True,'rounds':len(result['state']['logs'])})
    summary = []
    for seed in [11,22,33]:
        rs = [r for r in rows if r['seed']==seed]
        zero = sum(r['zero_observed_mse'] for r in rs)
        summary.append({'seed':seed,'pooled_mse_to_zero':{name:sum(r['metrics'][name]['observed_centered_mse'] for r in rs)/zero for name in rows[0]['metrics']}})
    improvement = sum(r['metrics']['full']['zero_minus_prediction_mse'] for r in rows)
    se = math.sqrt(sum(r['metrics']['full']['mc_only_standard_error_of_difference']**2 for r in rows))
    lower = improvement-1.96*se
    passed = (all(r['pooled_mse_to_zero']['full']<=.8 for r in summary)
              and all(r['metrics']['full']['mse_to_observed_zero']<1 for r in rows) and lower>0)
    np.savez_compressed(rawout,**arrays)
    write_json(output,{'pass':bool(passed),'source_commit':source,'source_sha256':file_hash(Path(__file__)),
        'rows':rows,'summary':summary,'bridges':bridges,'pooled_mc_only_lower95_improvement':lower,
        'raw_artifact_uri':rawout.relative_to(ROOT).as_posix(),'raw_artifact_sha256':file_hash(rawout),
        'inputs':[{'uri':e['raw_artifact_uri'],'sha256':e['raw_artifact_sha256']} for e in evidence],
        'recorded_selected_control_changes':visits,'replay_real_sgd_steps':replayed_rounds*24,
        'new_counterfactual_local_probes':0,'extra_gradient_or_auxiliary_sgd_steps':0,'new_independent_performance_runs':0,
        'formal_full_control_feedback_fee':None,'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu,
        'gate':'Primary full3526 fixed -0.5 last control innovation: all3 pooled observed mean-update MSE/zero<=.8; all12 ratios<1; pooled MC-only lower95 of zero-minus-prediction MSE>0. Head/bias ablations cannot replace primary. No coefficient/phase/rank search.',
        'limitations':'Stationary latent-gradient plus independent-noise motivation is not assumed true. Old models, local multi-step paths, and stale controls violate that idealization. Eight existing independent draws estimate conditional means; observed MSE includes finite-MC error and unclipped correction is reported. MC interval omits trajectory uncertainty and is not F1 significance. Full selected controls are available internally after actual SCAFFOLD updates but need an explicitly measured feedback interface before a policy may consume them. No free unselected probes, changed training, or new reserved evaluation.'})
    print(json.dumps({'pass':bool(passed),'summary':summary,'mc_lower95':lower}),flush=True)


if __name__=='__main__': main()
