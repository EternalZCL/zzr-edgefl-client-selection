"""Pay the unavoidable sequential anchor stage before judging its information.

Only the uniformly chosen anchor's current full-training gradient can enter
the selection rule. Offline all-client gradients enumerate hypothetical
anchors; the selector itself accepts exactly one observed gradient. The six
real local updates would still use one common old global model/control.
"""
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import file_hash,load_json
from flbench.research import write_json


def choose_after_anchor(pool,observed_gradient,old_gradients,predicted_updates):
    """No matrix of current unselected gradients is accepted by this rule."""
    import numpy as np
    anchor=int(pool[0])
    assert observed_gradient.shape==(3526,) and old_gradients.shape==(30,3526)
    direction=old_gradients.mean(0)+observed_gradient-old_gradients[anchor]
    score=predicted_updates@direction
    return np.r_[anchor,pool[1:][np.argsort(-score[pool[1:]],kind='stable')[:5]]],direction


def main():
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    import torch
    from scipy.stats import spearmanr
    from benchmark.data import load_prepared
    from benchmark.model import build_model
    from benchmark.accounting import measure_round_cost
    output=ROOT/'agents/zzr/evidence/sequential-anchor-feasibility.json'
    rawout=ROOT/'artifacts/zzr-diagnostics/sequential-anchor-v1.npz'
    if output.exists() or rawout.exists(): raise FileExistsError('Preserve original anchor feasibility diagnosis')
    source=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    uri=Path(__file__).relative_to(ROOT).as_posix()
    assert subprocess.check_output(['git','show',source+':'+uri],cwd=ROOT)==Path(__file__).read_bytes()
    inputs=[]
    def remember(uri):
        inputs.append(dict(uri=uri,sha256=file_hash(ROOT/uri)))
        return ROOT/uri
    evidence=[load_json(remember('agents/zzr/evidence/'+name)) for name in
        ['prototype-noise-floor-diagnosis.json','covariance-path-diagnosis.json',
         'empirical-gradient-transport-diagnosis.json','local-gain-utility-diagnosis.json','empirical-path-diagnosis.json']]
    for e in evidence: assert file_hash(ROOT/e['raw_artifact_uri'])==e['raw_artifact_sha256']
    samples,states,historical,utility,empirical=[np.load(remember(e['raw_artifact_uri']),allow_pickle=False) for e in evidence]
    cfg=load_json(remember('configs/benchmark/hapt_v1.json'));cost=load_json(remember('configs/system/cost_model.json'))
    data=load_prepared(ROOT,scenario='natural_heterogeneous',evaluation_stage='development')
    model=build_model(cfg)
    def unflatten(a):
        offset=0;state={}
        for name,v in model.state_dict().items():
            n=v.numel();state[name]=torch.tensor(a[offset:offset+n],dtype=v.dtype).reshape(v.shape);offset+=n
        assert offset==len(a)==3526
        return state
    rows,arrays=[],{}
    passes=0;examples=0;reference_checks=0;max_global_gradient_error=0.
    start,cpu=time.perf_counter(),time.process_time()
    for index,seed in enumerate((11,22,33),1):
        folder=f'artifacts/zzr-r27-phased-forecast-v1-{index:03d}'
        summary=load_json(remember(folder+'/summary.json'))
        log=json.loads(remember(folder+'/rounds.jsonl').read_text().splitlines()[0])
        speed=np.array([summary['speed_multipliers'][str(c)] for c in range(1,31)])
        effective=dict(cost)
        effective['server_round_seconds']+=cost['scaffold_server_extra_seconds']+cost['selector_seconds']['uniform']
        effective['reference_train_step_seconds']=cost['scaffold_train_step_seconds']
        server_seconds=effective['server_round_seconds']
        messages={i:(log['down_bytes']//6,log['up_bytes']//6) for i in range(30)}
        clients=[SimpleNamespace(client_id=i,compute_time_multiplier=float(speed[i])) for i in range(30)]
        measured=measure_round_cost(cfg,clients,messages,effective)
        device=np.array([measured['client_seconds'][i] for i in range(30)])
        selected0=np.array(log['selected_clients'])-1
        assert abs(server_seconds+device[selected0].max()-log['sim_seconds_used'])<1e-12
        # Compare two actual accounting calls with the direct stage formula.
        for anchor in range(30):
            rest=[i for i in range(30) if i!=anchor][:5]
            a=measure_round_cost(cfg,[clients[anchor]],messages,effective)
            b=measure_round_cost(cfg,[clients[i] for i in rest],messages,effective)
            assert abs(a['sim_seconds']+b['sim_seconds']-server_seconds
                       -(server_seconds+device[anchor]+device[rest].max()))<1e-12
            assert a['training_steps']+b['training_steps']==24
        for rnd in (25,50,75,100):
            key=f'{seed}_{rnd}';state=unflatten(states[f'model_{key}'])
            server=states[f'server_{key}'];ci=states[f'controls_{key}'];old=historical[f'gradient_{key}']
            predicted=.4*(server+old-ci)
            np.testing.assert_array_equal(predicted,historical[f'stale_gradient_{key}'])
            current=[]
            for client in range(1,31):
                model.load_state_dict(state);model.zero_grad(set_to_none=True)
                x,y=data.train[client]
                torch.nn.functional.cross_entropy(model(x),y).backward()
                g=torch.cat([p.grad.detach().flatten() for p in model.parameters()]).double().numpy()
                current.append(g);passes+=1;examples+=len(y)
                # Exact check against the existing first full-gradient step.
                correction=server.astype(np.float32)-ci[client-1].astype(np.float32)
                corrected=(g.astype(np.float32)+correction).astype(np.float64)
                np.testing.assert_array_equal(.4*corrected,empirical[f'linear_{key}'][client-1]);reference_checks+=1
            current=np.stack(current);true_gradient=utility[f'global_gradient_{key}']
            error=float(np.max(abs(current.mean(0)-true_gradient)))
            assert error<5e-6;max_global_gradient_error=max(error,max_global_gradient_error)
            directions=old.mean(0)[None,:]+current-old
            np.testing.assert_allclose(directions.mean(0),current.mean(0),atol=1e-12,rtol=0)
            heldout=samples[f'full_update_samples_{key}'][:,4:]
            us=np.einsum('crd,d->cr',heldout,true_gradient);values=us.mean(1)
            pools=utility[f'pools_{key}'];selections={'random':pools[:,:6]}
            choices=[]
            for pool in pools:
                chosen,direction=choose_after_anchor(pool,current[pool[0]],old,predicted)
                assert len(set(chosen))==6 and chosen[0]==pool[0]
                np.testing.assert_allclose(direction,directions[pool[0]],atol=1e-14,rtol=0)
                choices.append(chosen)
            selections['anchor_cv']=np.stack(choices)
            fixed_scores={'stale_cache':predicted@old.mean(0),'oracle_current_gradient':predicted@true_gradient}
            for name,score in fixed_scores.items():
                selections[name]=np.stack([np.r_[p[0],p[1:][np.argsort(-score[p[1:]],kind='stable')[:5]]] for p in pools])
            metrics={};coeff={};progress={};durations={}
            for name,s in selections.items():
                g=values[s].mean(1)
                seq=server_seconds+device[s[:,0]]+device[s[:,1:]].max(1)
                par=server_seconds+device[s].max(1)
                assert np.all(seq>par)
                variants=[(name+'_sequential',seq)]
                if name in ('random','anchor_cv'): variants.append((name+'_parallel_reference',par))
                for label,t in variants:
                    rate=float(g.mean()/t.mean())
                    metrics[label]=dict(progress_rate=rate,mean_seconds=float(t.mean()))
                    coeff[label]=np.bincount(s.ravel(),minlength=30)/(512*6)/t.mean()
                    progress[label]=g;durations[label]=t
                arrays[f'selected_{name}_{key}']=s
            baseline='random_parallel_reference'
            scale=float(np.sqrt(np.mean(np.square(progress[baseline]/durations[baseline]))))
            for name,m in metrics.items():
                if name==baseline: continue
                difference=m['progress_rate']-metrics[baseline]['progress_rate'];dc=coeff[name]-coeff[baseline]
                assert abs(difference-float(dc@values))<1e-12
                influence=(progress[name]-m['progress_rate']*durations[name])/durations[name].mean()
                influence-=(progress[baseline]-metrics[baseline]['progress_rate']*durations[baseline])/durations[baseline].mean()
                m.update(rate_difference=difference,draw_mc_se=float(np.sqrt(np.sum(dc**2*us.var(1,ddof=1)/4))),
                         pool_mc_se=float(influence.std(ddof=1)/np.sqrt(512)))
            cosines=(directions@true_gradient)/(np.linalg.norm(directions,axis=1)*np.linalg.norm(true_gradient))
            rhos=[float(spearmanr(predicted@d,values).statistic) for d in directions]
            row=dict(seed=seed,round=rnd,metrics=metrics,baseline_rms_rate=scale,
                mean_uniform_anchor_gradient_cosine=float(cosines.mean()),mean_uniform_anchor_score_rho=float(np.mean(rhos)),
                serial_to_same_selection_parallel=metrics['anchor_cv_sequential']['mean_seconds']/metrics['anchor_cv_parallel_reference']['mean_seconds'])
            rows.append(row)
            for name,a in [('current_full_gradients',current),('anchor_directions',directions),('pools',pools),('device_seconds',device)]:
                arrays[f'{name}_{key}']=a
            print(json.dumps(dict(seed=seed,round=rnd,rate_difference=metrics['anchor_cv_sequential']['rate_difference'],
                stage_time_ratio=row['serial_to_same_selection_parallel'],mean_direction_cos=row['mean_uniform_anchor_gradient_cosine'])),flush=True)
    summary=[]
    for seed in (11,22,33):
        rs=[r for r in rows if r['seed']==seed];normalizer=sum(r['baseline_rms_rate'] for r in rs)
        summary.append(dict(seed=seed,
            sequential_normalized_rate_gain=sum(r['metrics']['anchor_cv_sequential']['rate_difference'] for r in rs)/normalizer,
            same_selection_parallel_normalized_rate_gain=sum(r['metrics']['anchor_cv_parallel_reference']['rate_difference'] for r in rs)/normalizer,
            perfect_direction_sequential_normalized_rate_gain=sum(r['metrics']['oracle_current_gradient_sequential']['rate_difference'] for r in rs)/normalizer,
            anchor_minus_stale_sequential_rate=sum(r['metrics']['anchor_cv_sequential']['progress_rate']-r['metrics']['stale_cache_sequential']['progress_rate'] for r in rs),
            mean_serial_time_ratio=float(np.mean([r['serial_to_same_selection_parallel'] for r in rs])),
            mean_anchor_direction_cosine=float(np.mean([r['mean_uniform_anchor_gradient_cosine'] for r in rs]))))
    primary=[r['metrics']['anchor_cv_sequential'] for r in rows]
    lower=sum(m['rate_difference'] for m in primary)-1.96*math.sqrt(sum(m['draw_mc_se']**2+m['pool_mc_se']**2 for m in primary))
    passed=(all(r['sequential_normalized_rate_gain']>=.1 for r in summary)
        and sum(r['anchor_minus_stale_sequential_rate']>0 for r in summary)>=2
        and sum(m['rate_difference']>0 for m in primary)>=9 and lower>0)
    np.savez_compressed(rawout,**arrays)
    write_json(output,dict(pass_optimistic_staged_cost=bool(passed),source_commit=source,source_sha256=file_hash(Path(__file__)),inputs=inputs,
        raw_artifact_uri=rawout.relative_to(ROOT).as_posix(),raw_artifact_sha256=file_hash(rawout),rows=rows,summary=summary,
        primary_mc_only_lower95=lower,full_gradient_reference_checks=reference_checks,max_population_gradient_error=max_global_gradient_error,
        offline_current_full_gradient_passes=passes,offline_current_gradient_examples=examples,new_sgd_steps=0,new_independent_performance_runs=0,
        two_stage_accounting_checks=90,formal_extra_gradient_or_message_cost=None,formal_selector_cost=None,
        wall_seconds=time.perf_counter()-start,cpu_seconds=time.process_time()-cpu,
        gate='Fixed single uniform anchor then5 of remaining11: all3 staged normalized first-order rate gains>=.1, >=2seed better than same-stage stale cache, >=9/12 positive gains, pooled conditional MC-only lower95>0. Original server once + full anchor device time + max other5 device time. All extra feedback fees omitted optimistically. No pilot-count/pool/phase/mixture search; oracle and impossible parallel reference cannot replace primary.',
        limitations='Only the already selected/trained anchor could expose its current gradient in a future protocol. All30 current gradients here enumerate separate hypothetical anchors offline, never jointly enter choose_after_anchor. All six updates must still start from one old global snapshot. First-order train utility, four heldout draws and512 pools are not finite-step CE or F1. A real staged implementation would need revised accounting/admission, exact extra compute/bytes and charges for an executed anchor if remaining training cannot fit. No shared protocol or production policy is changed. Oracle direction is a reference, not a mathematical bound on every possible scheme.'))
    print(json.dumps(dict(pass_optimistic_staged_cost=bool(passed),summary=summary,mc_lower95=lower,
                          wall_seconds=time.perf_counter()-start)),flush=True)


if __name__=='__main__': main()
