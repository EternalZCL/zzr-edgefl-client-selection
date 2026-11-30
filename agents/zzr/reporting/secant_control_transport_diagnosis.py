"""Past-only scalar secant transport of a client's path-averaged gradient.

For K4 local gradient evaluations, the constant-direction mean evaluation
position is w_before-3/8*local_update. A nonnegative scalar least-squares
secant uses the last two such anchors and controls. A fixed self-consistent
local-path correction gives d=lambda/(1+beta*lambda)*(w-anchor-beta*c),
where beta=(K-1)*eta/2=.15. This is a falsifiable approximation, not an exact
Hessian or convergence claim. No coefficient/phase search is performed.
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
from flbench.repository import load_json,file_hash
from flbench.research import write_json


def main():
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    import torch
    import benchmark.simulator as sim
    from benchmark.data import load_prepared
    from baselines.uniform import UniformPolicy
    from agents.zzr.test_compact_forecast import same
    output = ROOT/'agents/zzr/evidence/secant-control-transport-diagnosis.json'
    rawout = ROOT/'artifacts/zzr-diagnostics/secant-control-transport-v1.npz'
    if output.exists() or rawout.exists(): raise FileExistsError('Preserve original diagnosis')
    source = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    uri = Path(__file__).relative_to(ROOT).as_posix()
    assert subprocess.check_output(['git','show',source+':'+uri],cwd=ROOT)==Path(__file__).read_bytes()
    evidence = [load_json(ROOT/'agents/zzr/evidence'/name) for name in
        ['prototype-noise-floor-diagnosis.json','covariance-path-diagnosis.json']]
    for e in evidence: assert file_hash(ROOT/e['raw_artifact_uri'])==e['raw_artifact_sha256']
    noise,frozen = [np.load(ROOT/e['raw_artifact_uri'],allow_pickle=False) for e in evidence]
    cfg = load_json(ROOT/'configs/benchmark/hapt_v1.json');cost = load_json(ROOT/'configs/system/cost_model.json')
    k,eta = cfg['training']['local_steps'],cfg['training']['initial_learning_rate']
    scale,beta = k*eta,(k-1)*eta/2
    fraction = (k-1)/(2*k)
    assert scale==.4 and abs(beta-.15)<1e-15 and fraction==.375
    # The assumed linear-gradient/mean-position equation must be solved exactly;
    # this does not assume actual nonlinear SGD follows that approximation.
    rng = np.random.default_rng(20261130)
    for curvature in [0.,.1,1.,10.,1000.]:
        gap,server = rng.normal(size=(2,7))
        d = curvature/(1+beta*curvature)*(gap-beta*server)
        np.testing.assert_allclose(d,curvature*(gap-beta*(server+d)),atol=2e-11,rtol=0)
    data = load_prepared(ROOT,scenario='natural_heterogeneous',evaluation_stage='development')
    ids = sorted(data.train);by_tensor = {x.data_ptr():c for c,(x,y) in data.train.items()}
    original_train,original_controls = sim.train_local,sim.scaffold_controls
    def flat(state): return torch.cat([v.detach().reshape(-1) for v in state.values()]).double().numpy()
    rows,arrays,bridges = [],{},[]
    visits,replay_rounds = 0,0
    start,cpu = time.perf_counter(),time.process_time()
    for index,seed in enumerate([11,22,33],1):
        folder = ROOT/'artifacts'/f'zzr-r27-phased-forecast-v1-{index:03d}'
        cp = folder/'checkpoint.pt';sha = file_hash(cp)
        old = torch.load(cp,weights_only=True,map_location='cpu')
        anchors,controls,slopes,signed_slopes,last_round,active = {},{},{},{},{},{}
        calls = 0
        def capture(model,dataset,generator,protocol,**kwargs):
            nonlocal calls
            rnd = calls//6+1
            if rnd in [25,50,75,100] and calls%6==0:
                key = f'{seed}_{rnd}'
                assert sorted(anchors)==ids
                current,server = flat(model.state_dict()),flat(kwargs['server_control'])
                np.testing.assert_array_equal(current,frozen[f'model_{key}'])
                np.testing.assert_array_equal(server,frozen[f'server_{key}'])
                np.testing.assert_array_equal(np.stack([controls[c] for c in ids]),frozen[f'controls_{key}'])
                anchor = np.stack([anchors[c] for c in ids]);lam = np.array([slopes[c] for c in ids])
                gap = current-anchor
                predicted = scale*(server+lam[:,None]/(1+beta*lam[:,None])*(gap-beta*server))
                raw = scale*(server+lam[:,None]*gap)
                draws = noise[f'full_update_samples_{key}'];mean = draws.mean(1);target = mean-mean.mean(0)
                zero = float(np.square(target).sum()/30)
                mc_noise = 29/30*float(np.square(draws-mean[:,None,:]).sum()/(30*7))/8
                metrics = {}
                for name,p in [('self_consistent',predicted),('uncorrected_path',raw)]:
                    centered = p-p.mean(0);mse = float(np.square(centered-target).sum()/30)
                    influence = 2/30*np.sum((draws-mean[:,None,:])*centered[:,None,:],axis=2)
                    se = math.sqrt(float(influence.var(1,ddof=1).sum()/8))
                    reduced = mean.copy();reduced[0] = draws[0,1:].mean(0);reduced -= reduced.mean(0)
                    changed = float((np.square(reduced)-np.square(centered-reduced)).sum()/30)
                    assert abs(changed-(zero-mse-influence[0,0]/7))<1e-11
                    metrics[name] = {'observed_centered_mse':mse,'mse_to_observed_zero':mse/zero,
                        'mc_corrected_mse':mse-mc_noise,'zero_minus_mse':zero-mse,'mc_se_difference':se}
                row = {'seed':seed,'round':rnd,'zero_observed_mse':zero,'mc_noise':mc_noise,'metrics':metrics,
                    'zero_curvature_clients':int(np.sum(lam==0)),'slope_min':float(lam.min()),'slope_max':float(lam.max()),
                    'ages':[rnd-last_round[c] for c in ids]}
                rows.append(row)
                for name,value in [('anchor',anchor),('slope',lam),('signed_slope',np.array([signed_slopes[c] for c in ids])),
                                   ('prediction',predicted),('uncorrected',raw)]: arrays[f'{name}_{key}'] = value
                print(json.dumps({'seed':seed,'round':rnd,'mse_zero':metrics['self_consistent']['mse_to_observed_zero'],
                    'raw_mse_zero':metrics['uncorrected_path']['mse_to_observed_zero'],'zero_slopes':row['zero_curvature_clients']}),flush=True)
            active.update(client=by_tensor[dataset[0].data_ptr()],round=rnd)
            answer = original_train(model,dataset,generator,protocol,**kwargs);calls += 1
            return answer
        def capture_controls(before,after,server,local,steps,lr):
            nonlocal visits
            updated,delta = original_controls(before,after,server,local,steps,lr)
            c = active['client'];control = flat(updated)
            anchor = flat(before)-fraction*(flat(before)-flat(after))
            value = 0.
            if c in anchors:
                displacement = anchor-anchors[c];norm = float(displacement@displacement)
                if norm>0: value = float((control-controls[c])@displacement/norm)
            assert math.isfinite(value)
            signed_slopes[c] = value;slopes[c] = max(0.,value)
            controls[c] = control;anchors[c] = anchor;last_round[c] = active['round'];visits += 1
            return updated,delta
        sim.train_local,sim.scaffold_controls = capture,capture_controls
        try:
            result = sim.run_experiment(ROOT,cfg,data,UniformPolicy(seed),cost,seed=seed,scaffold=True,
                max_rounds=None,budget_seconds=cfg['evaluation']['budget_sim_seconds'],capture_curve=True)
        finally: sim.train_local,sim.scaffold_controls = original_train,original_controls
        for key in ['model','logs','curve','server_control','client_controls','client_rng','policy']:
            assert same(result['state'][key],old[key]),key
        assert file_hash(cp)==sha and result['summary']['mean_client_macro_f1']==load_json(folder/'summary.json')['mean_client_macro_f1']
        replay_rounds += len(result['state']['logs'])
        bridges.append({'seed':seed,'checkpoint_sha256':sha,'all_state_bridge':True,'rounds':len(result['state']['logs'])})
    summary = []
    for seed in [11,22,33]:
        rs = [r for r in rows if r['seed']==seed]
        totals = {name:sum(r['metrics'][name]['observed_centered_mse'] for r in rs) for name in rows[0]['metrics']}
        summary.append({'seed':seed,'mse_to_zero':totals['self_consistent']/sum(r['zero_observed_mse'] for r in rs),
            'self_consistent_to_uncorrected_path':totals['self_consistent']/totals['uncorrected_path']})
    lower = sum(r['metrics']['self_consistent']['zero_minus_mse'] for r in rows)-1.96*math.sqrt(sum(r['metrics']['self_consistent']['mc_se_difference']**2 for r in rows))
    passed = (all(r['mse_to_zero']<=.8 and r['self_consistent_to_uncorrected_path']<=.9 for r in summary)
              and all(r['metrics']['self_consistent']['mse_to_observed_zero']<1 for r in rows) and lower>0)
    np.savez_compressed(rawout,**arrays)
    write_json(output,{'pass':bool(passed),'source_commit':source,'source_sha256':file_hash(Path(__file__)),
        'rows':rows,'summary':summary,'bridges':bridges,'pooled_mc_only_lower95_improvement':lower,
        'raw_artifact_uri':rawout.relative_to(ROOT).as_posix(),'raw_artifact_sha256':file_hash(rawout),
        'inputs':[{'uri':e['raw_artifact_uri'],'sha256':e['raw_artifact_sha256']} for e in evidence],
        'path_anchor_fraction':fraction,'local_path_feedback_scale':beta,'selected_only_updates':visits,
        'replay_real_sgd_steps':replay_rounds*24,'new_counterfactual_local_probes':0,'auxiliary_sgd_steps':0,
        'new_independent_performance_runs':0,'formal_server_cost':None,
        'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu,
        'gate':'All3 primary pooled self-consistent observed full3526 MSE/zero<=.8 and /uncorrected-path<=.9; all12 MSE/zero<1; pooled MC-only lower95 improvement>0. Fixed nonnegative scalar least-squares slope, mean-position fraction(K-1)/(2K), no tuned constants or phase search.',
        'limitations':'Path-anchor formula assumes locally constant corrected direction; isotropic positive curvature is a modeling restriction and may fail for a nonlinear MLP. Slopes mix stochastic noise with true curvature; no claim of a Hessian estimate. Previous local model/global snapshots and controls are server-internal past data but need explicitly paid interface/state handling to become a policy. Diagnostic current target is never used to fit slopes. Exact replay does not supply a new independent F1 result.'})
    print(json.dumps({'pass':bool(passed),'summary':summary,'mc_lower95':lower}),flush=True)


if __name__=='__main__': main()
