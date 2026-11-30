"""Does a past paired full-training loss decrease predict global utility?

Unlike absolute loss or differences between noisy visits, gain measures the
same client's same complete training set before/after its actual four steps.
Only past gains rank clients. Current global training gradients and existing
independent update draws evaluate the hypothesis offline, never as policy
inputs. Omitted extra feedback costs make this an optimistic screen.
"""
import copy
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import file_hash,load_json
from flbench.research import write_json


def main():
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    import torch
    import benchmark.simulator as sim
    from benchmark.data import load_prepared
    from benchmark.accounting import measure_round_cost
    from baselines.uniform import UniformPolicy
    from scipy.stats import spearmanr
    from agents.zzr.test_compact_forecast import same
    output = ROOT/'agents/zzr/evidence/local-gain-utility-diagnosis.json'
    rawout = ROOT/'artifacts/zzr-diagnostics/local-gain-utility-v1.npz'
    if output.exists() or rawout.exists(): raise FileExistsError('Preserve original paired-local-gain diagnosis')
    source = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    uri = Path(__file__).relative_to(ROOT).as_posix()
    assert subprocess.check_output(['git','show',source+':'+uri],cwd=ROOT)==Path(__file__).read_bytes()
    evidence = [load_json(ROOT/'agents/zzr/evidence'/name) for name in
                ['prototype-noise-floor-diagnosis.json','covariance-path-diagnosis.json']]
    for e in evidence: assert file_hash(ROOT/e['raw_artifact_uri'])==e['raw_artifact_sha256']
    samples,states = [np.load(ROOT/e['raw_artifact_uri'],allow_pickle=False) for e in evidence]
    cfg = load_json(ROOT/'configs/benchmark/hapt_v1.json');cost = load_json(ROOT/'configs/system/cost_model.json')
    data = load_prepared(ROOT,scenario='natural_heterogeneous',evaluation_stage='development')
    ids = sorted(data.train);by_tensor = {x.data_ptr():c for c,(x,_) in data.train.items()}
    xall = torch.cat([data.train[c][0] for c in ids]);yall = torch.cat([data.train[c][1] for c in ids])
    weight = torch.cat([torch.full((len(data.train[c][1]),),1/(30*len(data.train[c][1]))) for c in ids])
    assert len(yall)==2748 and abs(float(weight.sum())-1)<1e-6
    original_train,original_controls = sim.train_local,sim.scaffold_controls
    def flat(s): return torch.cat([v.detach().flatten() for v in s.values()]).double().numpy()
    rows,arrays,bridges = [],{},[]
    replay_rounds = 0;passes = 0;examples = 0;global_gradient_passes = 0
    start,cpu = time.perf_counter(),time.process_time()
    for index,seed in enumerate((11,22,33),1):
        folder = ROOT/'artifacts'/f'zzr-r27-phased-forecast-v1-{index:03d}'
        cp = folder/'checkpoint.pt';cp_sha = file_hash(cp)
        old = torch.load(cp,weights_only=True,map_location='cpu');saved_summary = load_json(folder/'summary.json')
        speeds = np.array([saved_summary['speed_multipliers'][str(c)] for c in ids])
        log = old['logs'][0]
        def duration(s):
            effective = dict(cost)
            effective['server_round_seconds']+=cost['scaffold_server_extra_seconds']+cost['selector_seconds']['uniform']
            effective['reference_train_step_seconds']=cost['scaffold_train_step_seconds']
            return measure_round_cost(cfg,[SimpleNamespace(client_id=i,compute_time_multiplier=s) for i in range(6)],
                {i:(log['down_bytes']//6,log['up_bytes']//6) for i in range(6)},effective)['sim_seconds']
        assert abs(duration(max(speeds[c-1] for c in log['selected_clients']))-log['sim_seconds_used'])<1e-12
        history,controls,active = {},{},{}
        calls = 0;shadow = None
        def capture(model,dataset,generator,protocol,**kwargs):
            nonlocal calls,shadow,passes,examples,global_gradient_passes
            rnd = calls//6+1;c = by_tensor[dataset[0].data_ptr()]
            if rnd in (25,50,75,100) and calls%6==0:
                key=f'{seed}_{rnd}';current = {n:v.detach().clone() for n,v in model.state_dict().items()}
                np.testing.assert_array_equal(flat(current),states[f'model_{key}'])
                np.testing.assert_array_equal(flat(kwargs['server_control']),states[f'server_{key}'])
                np.testing.assert_array_equal(np.stack([controls[c] for c in ids]),states[f'controls_{key}'])
                if shadow is None: shadow=copy.deepcopy(model)
                shadow.load_state_dict(current);shadow.zero_grad(set_to_none=True)
                objective=(torch.nn.functional.cross_entropy(shadow(xall),yall,reduction='none')*weight).sum()
                objective.backward()
                global_gradient=torch.cat([p.grad.detach().flatten() for p in shadow.parameters()]).double().numpy()
                global_gradient_passes+=1
                u=samples[f'full_update_samples_{key}'];mean=u.mean(1);population=mean.mean(0)
                utility_samples=np.einsum('crd,d->cr',u,global_gradient);utility=utility_samples.mean(1)
                gains=np.array([history[c]['gain'] for c in ids]);rms=np.array([history[c]['rms'] for c in ids])
                rng=np.random.default_rng(20261130000+seed*1000+rnd)
                pools=np.stack([rng.choice(30,12,replace=False) for _ in range(512)])
                selections={'random':pools[:,:6]}
                for name,score in [('gain',gains),('rms',rms)]:
                    selections[name]=np.stack([np.r_[p[:1],p[1:][np.argsort(-score[p[1:]],kind='stable')[:5]]] for p in pools])
                metrics={};coefficients={};contributions={};durations={}
                for name,s in selections.items():
                    progress=utility[s].mean(1)
                    seconds=np.array([duration(speed) for speed in speeds[s].max(1)])
                    expected_update=mean[s].mean((0,1))
                    cosine=float(expected_update@population/np.linalg.norm(expected_update)/np.linalg.norm(population))
                    rate=float(progress.mean()/seconds.mean())
                    metrics[name]=dict(mean_directional_progress=float(progress.mean()),mean_seconds=float(seconds.mean()),
                        progress_rate=rate,cosine_to_uniform_mean=cosine)
                    coefficients[name]=np.bincount(s.ravel(),minlength=30)/(512*6)/seconds.mean()
                    contributions[name]=progress;durations[name]=seconds
                diff=metrics['gain']['progress_rate']-metrics['random']['progress_rate']
                coefficients_difference=coefficients['gain']-coefficients['random']
                assert abs(diff-float(coefficients_difference@utility))<1e-12
                draw_se=float(np.sqrt(np.sum(coefficients_difference**2*utility_samples.var(1,ddof=1)/8)))
                influence=(contributions['gain']-metrics['gain']['progress_rate']*durations['gain'])/durations['gain'].mean()
                influence-=(contributions['random']-metrics['random']['progress_rate']*durations['random'])/durations['random'].mean()
                pool_se=float(influence.std(ddof=1)/np.sqrt(512))
                scale=float(np.sqrt(np.mean(np.square(contributions['random']/durations['random']))))
                row=dict(seed=seed,round=rnd,metrics=metrics,gain_utility_spearman=float(spearmanr(gains,utility).statistic),
                    rms_utility_spearman=float(spearmanr(rms,utility).statistic),rate_difference=diff,
                    draw_mc_se=draw_se,pool_mc_se=pool_se,baseline_rms_rate=scale,
                    minimum_past_round=min(history[c]['round'] for c in ids),negative_past_gains=int(np.sum(gains<0)))
                rows.append(row)
                for name,a in [('global_gradient',global_gradient),('historical_gain',gains),('historical_rms',rms),
                               ('utility_samples',utility_samples),('pools',pools)]: arrays[f'{name}_{key}']=a
                for name,a in selections.items(): arrays[f'selected_{name}_{key}']=a
                print(json.dumps({k:row[k] for k in ('seed','round','gain_utility_spearman','rms_utility_spearman','rate_difference')}),flush=True)
            private=generator.get_state().clone();global_rng=torch.random.get_rng_state().clone()
            with torch.no_grad(): before=float(torch.nn.functional.cross_entropy(model(dataset[0]),dataset[1]))
            assert torch.equal(private,generator.get_state()) and torch.equal(global_rng,torch.random.get_rng_state())
            answer=original_train(model,dataset,generator,protocol,**kwargs)
            private=generator.get_state().clone();global_rng=torch.random.get_rng_state().clone()
            with torch.no_grad(): after=float(torch.nn.functional.cross_entropy(model(dataset[0]),dataset[1]))
            assert torch.equal(private,generator.get_state()) and torch.equal(global_rng,torch.random.get_rng_state())
            active.update(client=c,gain=before-after,before=before,after=after,rms=answer['loss_rms'],round=rnd)
            passes+=2;examples+=2*len(dataset[1]);calls+=1
            return answer
        def capture_controls(before,after,server,local,steps,lr):
            updated,delta=original_controls(before,after,server,local,steps,lr)
            c=active['client'];controls[c]=flat(updated)
            history[c]={key:active[key] for key in ('gain','before','after','rms','round')}
            return updated,delta
        sim.train_local,sim.scaffold_controls=capture,capture_controls
        try:
            result=sim.run_experiment(ROOT,cfg,data,UniformPolicy(seed),cost,seed=seed,scaffold=True,
                max_rounds=None,budget_seconds=cfg['evaluation']['budget_sim_seconds'],capture_curve=True)
        finally: sim.train_local,sim.scaffold_controls=original_train,original_controls
        for key in ('model','logs','curve','server_control','client_controls','client_rng','policy'):
            assert same(result['state'][key],old[key]),key
        assert file_hash(cp)==cp_sha and result['summary']['mean_client_macro_f1']==saved_summary['mean_client_macro_f1']
        replay_rounds+=len(result['state']['logs'])
        bridges.append(dict(seed=seed,checkpoint_sha256=cp_sha,all_state_bridge=True,rounds=len(result['state']['logs'])))
    summary=[]
    for seed in (11,22,33):
        rs=[r for r in rows if r['seed']==seed]
        summary.append(dict(seed=seed,mean_gain_utility_spearman=float(np.mean([r['gain_utility_spearman'] for r in rs])),
            normalized_rate_improvement=sum(r['rate_difference'] for r in rs)/sum(r['baseline_rms_rate'] for r in rs),
            gain_minus_rms_rate=sum(r['metrics']['gain']['progress_rate']-r['metrics']['rms']['progress_rate'] for r in rs)))
    lower=sum(r['rate_difference'] for r in rows)-1.96*math.sqrt(sum(r['draw_mc_se']**2+r['pool_mc_se']**2 for r in rows))
    passed=(all(r['mean_gain_utility_spearman']>=.5 and r['normalized_rate_improvement']>=.1 for r in summary)
        and sum(r['gain_minus_rms_rate']>0 for r in summary)>=2
        and all(r['metrics']['gain']['cosine_to_uniform_mean']>=.95 for r in rows)
        and sum(r['rate_difference']>0 for r in rows)>=9 and lower>0)
    np.savez_compressed(rawout,**arrays)
    write_json(output,dict(pass_optimistic_utility=bool(passed),source_commit=source,source_sha256=file_hash(Path(__file__)),
        inputs=[dict(uri=e['raw_artifact_uri'],sha256=e['raw_artifact_sha256']) for e in evidence],
        raw_artifact_uri=rawout.relative_to(ROOT).as_posix(),raw_artifact_sha256=file_hash(rawout),
        rows=rows,summary=summary,bridges=bridges,mc_only_pooled_lower95=lower,
        paired_full_training_forward_passes=passes,paired_forward_examples=examples,
        diagnostic_global_gradient_passes=global_gradient_passes,global_gradient_examples=2748*global_gradient_passes,
        replay_real_sgd_steps=24*replay_rounds,auxiliary_sgd_steps=0,new_counterfactual_local_probes=0,
        new_independent_performance_runs=0,formal_extra_local_cost=None,formal_extra_server_cost=None,
        wall_seconds=time.perf_counter()-start,cpu_seconds=time.process_time()-cpu,
        gate='Fixed raw past full-training paired CE decrease; pool12 randomanchor+top5. All3 mean utilitySpearman>=.5 and sum rate gains>=.1 sum baselineRMSrate; >=2/3 better than RMS; all12 mean directioncos>=.95; >=9/12 positive rate gains; pooled approximate MC-only lower95>0. All extra telemetry costs omitted optimistically. No score normalization/phase/pool/anchor search.',
        limitations='First-order global equal-client training-CE utility is not finite-step loss improvement or Macro-F1. Unselected current gradients/conditional updates are offline targets, never predictor inputs. Eight update draws and512 pools are MC diagnostic replicates, not FL seeds; combined SE is an approximate decomposition and not performance significance. Full-training local before/after forwards, scalar encoding and server bookkeeping require real additional fees if deployed. Scores can be negative; no clipping. The random anchor preserves a nonzero1/30 inclusion floor but not equal marginals.'))
    print(json.dumps(dict(pass_optimistic_utility=bool(passed),summary=summary,mc_lower95=lower,
                          wall_seconds=time.perf_counter()-start)),flush=True)


if __name__=='__main__': main()
