"""Separate stochastic-control measurement noise from scalar transport limits.

After each real selected participation, retain its full empirical training
gradient at the received global model, computed on an independent shadow.
This extra information is not the failed control/path-anchor secant and is
not free production feedback. No fitted correction of old results occurs.
"""
import copy
import json
import math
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
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    import torch
    import benchmark.simulator as sim
    from benchmark.data import load_prepared
    from baselines.uniform import UniformPolicy
    from agents.zzr.test_compact_forecast import same
    output = ROOT/'agents/zzr/evidence/empirical-gradient-transport-diagnosis.json'
    rawout = ROOT/'artifacts/zzr-diagnostics/empirical-gradient-transport-v1.npz'
    if output.exists() or rawout.exists(): raise FileExistsError('Preserve original empirical-gradient diagnosis')
    source = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    uri = Path(__file__).relative_to(ROOT).as_posix()
    assert subprocess.check_output(['git','show',source+':'+uri],cwd=ROOT) == Path(__file__).read_bytes()
    evidence = [load_json(ROOT/'agents/zzr/evidence'/name) for name in
                ['prototype-noise-floor-diagnosis.json','covariance-path-diagnosis.json']]
    for e in evidence: assert file_hash(ROOT/e['raw_artifact_uri']) == e['raw_artifact_sha256']
    samples,states = [np.load(ROOT/e['raw_artifact_uri'],allow_pickle=False) for e in evidence]
    cfg = load_json(ROOT/'configs/benchmark/hapt_v1.json');cost = load_json(ROOT/'configs/system/cost_model.json')
    k,eta = cfg['training']['local_steps'],cfg['training']['initial_learning_rate']
    scale,beta = k*eta,(k-1)*eta/2
    assert scale==.4 and abs(beta-.15)<1e-15
    # The proposed scalar local-position equation has this exact solution.
    rng = np.random.default_rng(20261130)
    for lam in (0.,.1,1.,10.,1000.):
        q,gap,server = rng.normal(size=(3,11))
        d = (q+lam*(gap-beta*server))/(1+beta*lam)
        np.testing.assert_allclose(d,q+lam*(gap-beta*(server+d)),atol=2e-11,rtol=0)
    data = load_prepared(ROOT,scenario='natural_heterogeneous',evaluation_stage='development')
    ids = sorted(data.train);by_tensor = {x.data_ptr():c for c,(x,_) in data.train.items()}
    original_train,original_controls = sim.train_local,sim.scaffold_controls
    def flat(s): return torch.cat([v.detach().flatten() for v in s.values()]).double().numpy()
    rows,arrays,bridges = [],{},[]
    passes,examples,replay_rounds = 0,0,0
    start,cpu = time.perf_counter(),time.process_time()
    for index,seed in enumerate((11,22,33),1):
        folder = ROOT/'artifacts'/f'zzr-r27-phased-forecast-v1-{index:03d}'
        cp = folder/'checkpoint.pt';cp_sha = file_hash(cp)
        old = torch.load(cp,weights_only=True,map_location='cpu')
        history,controls,active = {},{},{}
        calls = 0; shadow = None
        def capture(model,dataset,generator,protocol,**kwargs):
            nonlocal calls,shadow,passes,examples
            rnd = calls//6+1;c = by_tensor[dataset[0].data_ptr()]
            if rnd in (25,50,75,100) and calls%6==0:
                key = f'{seed}_{rnd}';current,server = flat(model.state_dict()),flat(kwargs['server_control'])
                local = np.stack([controls[c] for c in ids])
                np.testing.assert_array_equal(current,states[f'model_{key}'])
                np.testing.assert_array_equal(server,states[f'server_{key}'])
                np.testing.assert_array_equal(local,states[f'controls_{key}'])
                anchors = np.stack([history[c]['anchor'] for c in ids])
                gradients = np.stack([history[c]['gradient'] for c in ids])
                slopes = np.array([history[c]['slope'] for c in ids])
                q = gradients-local
                d = (q+slopes[:,None]*(current-anchors-beta*server))/(1+beta*slopes[:,None])
                predictions = dict(transport=scale*(server+d),stale_gradient=scale*(server+q))
                u = samples[f'full_update_samples_{key}'];means = u.mean(1);target = means-means.mean(0)
                zero = float(np.square(target).sum()/30)
                mc_noise = 29/30*float(np.square(u-means[:,None,:]).sum()/(30*7))/8
                metrics = {}
                for name,p in predictions.items():
                    centered = p-p.mean(0);mse = float(np.square(centered-target).sum()/30)
                    influence = 2/30*np.sum((u-means[:,None,:])*centered[:,None,:],axis=2)
                    se = math.sqrt(float(influence.var(1,ddof=1).sum()/8))
                    reduced = means.copy();reduced[0] = u[0,1:].mean(0);reduced -= reduced.mean(0)
                    changed = float((np.square(reduced)-np.square(centered-reduced)).sum()/30)
                    assert abs(changed-(zero-mse-influence[0,0]/7)) < 1e-11
                    metrics[name] = dict(observed_mse=mse,mse_to_zero=mse/zero,mc_corrected_mse=mse-mc_noise,
                                         zero_minus_mse=zero-mse,mc_se_difference=se)
                    arrays[f'{name}_{key}'] = p
                rows.append(dict(seed=seed,round=rnd,metrics=metrics,zero_observed_mse=zero,mc_noise=mc_noise,
                    zero_slopes=int(np.sum(slopes==0)),slope_min=float(slopes.min()),slope_max=float(slopes.max()),
                    ages=[rnd-history[c]['round'] for c in ids]))
                for name,a in [('anchor',anchors),('gradient',gradients),('slope',slopes)]: arrays[f'{name}_{key}'] = a
                print(json.dumps(dict(seed=seed,round=rnd,transport_mse_zero=metrics['transport']['mse_to_zero'],
                    stale_mse_zero=metrics['stale_gradient']['mse_to_zero'],zero_slopes=int(np.sum(slopes==0)))),flush=True)
            # Full-gradient extra work is separate from the original real SGD.
            if shadow is None: shadow = copy.deepcopy(model)
            snapshot = {n:v.detach().clone() for n,v in model.state_dict().items()}
            private = generator.get_state().clone();global_rng = torch.random.get_rng_state().clone()
            shadow.load_state_dict(snapshot);shadow.zero_grad(set_to_none=True)
            x,y = dataset
            loss = torch.nn.functional.cross_entropy(shadow(x),y)
            loss.backward()
            gradient = torch.cat([p.grad.detach().flatten() for p in shadow.parameters()]).double().numpy()
            assert np.isfinite(gradient).all() and torch.isfinite(loss)
            assert same(model.state_dict(),snapshot)
            assert torch.equal(private,generator.get_state()) and torch.equal(global_rng,torch.random.get_rng_state())
            anchor = flat(snapshot);lam = 0.;raw = 0.
            if c in history:
                a = anchor-history[c]['anchor'];norm = float(a@a)
                if norm>0: raw = float((gradient-history[c]['gradient'])@a/norm);lam = max(0.,raw)
            active.update(client=c,gradient=gradient,anchor=anchor,slope=lam,signed_slope=raw,round=rnd)
            passes += 1;examples += len(y)
            answer = original_train(model,dataset,generator,protocol,**kwargs)
            calls += 1
            return answer
        def capture_controls(before,after,server,local,steps,lr):
            updated,delta = original_controls(before,after,server,local,steps,lr)
            c = active['client'];controls[c] = flat(updated)
            history[c] = {key:active[key] for key in ('gradient','anchor','slope','signed_slope','round')}
            return updated,delta
        sim.train_local,sim.scaffold_controls = capture,capture_controls
        try:
            result = sim.run_experiment(ROOT,cfg,data,UniformPolicy(seed),cost,seed=seed,scaffold=True,
                max_rounds=None,budget_seconds=cfg['evaluation']['budget_sim_seconds'],capture_curve=True)
        finally: sim.train_local,sim.scaffold_controls = original_train,original_controls
        for key in ('model','logs','curve','server_control','client_controls','client_rng','policy'):
            assert same(result['state'][key],old[key]),key
        assert file_hash(cp)==cp_sha
        assert result['summary']['mean_client_macro_f1']==load_json(folder/'summary.json')['mean_client_macro_f1']
        replay_rounds += len(result['state']['logs'])
        bridges.append(dict(seed=seed,checkpoint_sha256=cp_sha,all_state_bridge=True,rounds=len(result['state']['logs'])))
    summary = []
    for seed in (11,22,33):
        rs = [r for r in rows if r['seed']==seed]
        sums = {m:sum(r['metrics'][m]['observed_mse'] for r in rs) for m in ('transport','stale_gradient')}
        summary.append(dict(seed=seed,transport_to_zero=sums['transport']/sum(r['zero_observed_mse'] for r in rs),
                            transport_to_stale=sums['transport']/sums['stale_gradient']))
    lower = sum(r['metrics']['transport']['zero_minus_mse'] for r in rows)-1.96*math.sqrt(sum(r['metrics']['transport']['mc_se_difference']**2 for r in rows))
    passed = (all(r['transport_to_zero']<=.5 and r['transport_to_stale']<=.8 for r in summary)
              and all(r['metrics']['transport']['mse_to_zero']<1 for r in rows) and lower>0)
    np.savez_compressed(rawout,**arrays)
    write_json(output,dict(pass_prediction=bool(passed),source_commit=source,source_sha256=file_hash(Path(__file__)),
        inputs=[dict(uri=e['raw_artifact_uri'],sha256=e['raw_artifact_sha256']) for e in evidence],
        raw_artifact_uri=rawout.relative_to(ROOT).as_posix(),raw_artifact_sha256=file_hash(rawout),
        rows=rows,summary=summary,bridges=bridges,pooled_mc_only_lower95=lower,
        auxiliary_full_training_gradient_passes=passes,auxiliary_gradient_examples=examples,
        auxiliary_sgd_steps=0,replay_real_sgd_steps=24*replay_rounds,new_counterfactual_local_probes=0,
        new_independent_performance_runs=0,formal_feedback_cost=None,
        wall_seconds=time.perf_counter()-start,cpu_seconds=time.process_time()-cpu,
        gate='All3 pooled full3526 transported observedMSE/zero<=.5 and /same-information no-transport<=.8; all12 MSE/zero<1; MC-only lower95 improvement>0. Fixed scalar nonnegative secant, original K4 eta.1 beta.15, no coefficient/rank/phase/anchor search.',
        limitations='Full empirical gradients are exact conditional on each received model but are not population gradients or noiseless FL trajectories. They require extra full-training backwards, full-vector feedback/cache and measured fees before deployment. Received-global anchors and deterministic empirical gradients avoid sharing the same local minibatch update noise; this is a different paid information diagnostic, not evidence that the prior control-anchor secant was corrected. Scalar isotropic curvature and constant-direction local mean position are approximations. No new F1, independent seed or data validation. If this diagnostic fails, stop scalar secant transport; do not scan anchor/clip/higher order to rescue it.'))
    print(json.dumps(dict(pass_prediction=bool(passed),summary=summary,mc_lower95=lower,
                          full_gradient_passes=passes,wall_seconds=time.perf_counter()-start)),flush=True)


if __name__=='__main__': main()
