"""Current global directions from the frozen training class-moment summaries.

The earlier four-step per-client prediction remains failed. This separately
tests the aggregate gradient direction at the current model, with the fixed
full-covariance cubature as primary and six centroids as information control.
No ranks, points, phases, or score transforms are searched.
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


def main():
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    import torch
    from benchmark.model import build_model
    from benchmark.accounting import measure_round_cost
    from scipy.stats import spearmanr
    output=ROOT/'agents/zzr/evidence/moment-global-direction-diagnosis.json'
    rawout=ROOT/'artifacts/zzr-diagnostics/moment-global-direction-v1.npz'
    if output.exists() or rawout.exists(): raise FileExistsError('Preserve original moment direction diagnosis')
    source=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    uri=Path(__file__).relative_to(ROOT).as_posix()
    assert subprocess.check_output(['git','show',source+':'+uri],cwd=ROOT)==Path(__file__).read_bytes()
    inputs=[]
    def remember(uri):
        inputs.append(dict(uri=uri,sha256=file_hash(ROOT/uri)))
        return ROOT/uri
    evidence=[load_json(remember('agents/zzr/evidence/'+name)) for name in
        ['covariance-path-diagnosis.json','prototype-gradient-diagnosis.json','prototype-noise-floor-diagnosis.json',
         'empirical-gradient-transport-diagnosis.json','local-gain-utility-diagnosis.json']]
    for e in evidence: assert file_hash(ROOT/e['raw_artifact_uri'])==e['raw_artifact_sha256']
    states,centroids,draws,historical,utility=[np.load(remember(e['raw_artifact_uri']),allow_pickle=False) for e in evidence]
    cfg=load_json(remember('configs/benchmark/hapt_v1.json'));cost=load_json(remember('configs/system/cost_model.json'))
    model=build_model(cfg)
    def unflatten(a):
        d={};offset=0
        for name,v in model.state_dict().items():
            size=v.numel();d[name]=torch.tensor(a[offset:offset+size],dtype=v.dtype).reshape(v.shape);offset+=size
        assert offset==3526
        return d
    synthetic={}
    for name,points,labels,weights in [
        ('covariance',states['points'],states['labels'],states['weights']),
        ('centroid',centroids['class_means'],np.tile(np.arange(6),(30,1)),centroids['class_priors'])]:
        assert points.shape[:2]==weights.shape==labels.shape and points.shape[0]==30
        np.testing.assert_allclose(weights.sum(1),1,atol=2e-7,rtol=0)
        keep=weights.reshape(-1)>0
        x=np.ascontiguousarray(points.reshape(-1,48)[keep],dtype=np.float32)
        y=np.ascontiguousarray(labels.reshape(-1)[keep],dtype=np.int64)
        w=np.ascontiguousarray(weights.reshape(-1)[keep]/30,dtype=np.float32)
        assert abs(float(w.sum())-1)<1e-6
        synthetic[name]=(x,y,w)
    def gradient(state,dataset):
        x,y,w=dataset;v={k:t.numpy() for k,t in state.items()}
        h=np.maximum(x@v['0.weight'].T+v['0.bias'],0)
        logits=h@v['2.weight'].T+v['2.bias']
        r=np.exp(logits-logits.max(1,keepdims=True));r/=r.sum(1,keepdims=True)
        r[np.arange(len(y)),y]-=1.;r*=w[:,None]
        dh=(r@v['2.weight'])*(h>0)
        g={'0.weight':dh.T@x,'0.bias':dh.sum(0),'2.weight':r.T@h,'2.bias':r.sum(0)}
        return np.concatenate([g[k].reshape(-1) for k in state]).astype(np.float64)
    rows,arrays=[],{}
    max_error=0.;examples=0;references=0
    start,cpu=time.perf_counter(),time.process_time()
    for index,seed in enumerate((11,22,33),1):
        folder=f'artifacts/zzr-r27-phased-forecast-v1-{index:03d}'
        summary=load_json(remember(folder+'/summary.json'))
        log=json.loads(remember(folder+'/rounds.jsonl').read_text().splitlines()[0])
        speeds=np.array([summary['speed_multipliers'][str(c)] for c in range(1,31)])
        def duration(s):
            effective=dict(cost);effective['server_round_seconds']+=cost['scaffold_server_extra_seconds']+cost['selector_seconds']['uniform']
            effective['reference_train_step_seconds']=cost['scaffold_train_step_seconds']
            return measure_round_cost(cfg,[SimpleNamespace(client_id=i,compute_time_multiplier=s) for i in range(6)],
                {i:(log['down_bytes']//6,log['up_bytes']//6) for i in range(6)},effective)['sim_seconds']
        times={s:duration(s) for s in (1,4,16)}
        assert abs(times[max(speeds[c-1] for c in log['selected_clients'])]-log['sim_seconds_used'])<1e-12
        for rnd in (25,50,75,100):
            key=f'{seed}_{rnd}';state=unflatten(states[f'model_{key}']);directions={}
            for name,dataset in synthetic.items():
                directions[name]=gradient(state,dataset)
                x,y,w=dataset;model.load_state_dict(state);model.zero_grad(set_to_none=True)
                loss=(torch.nn.functional.cross_entropy(model(torch.from_numpy(x)),torch.from_numpy(y),reduction='none')*torch.from_numpy(w)).sum()
                loss.backward()
                expected=torch.cat([p.grad.detach().flatten() for p in model.parameters()]).double().numpy()
                error=float(np.max(abs(expected-directions[name])));assert error<5e-6
                max_error=max(error,max_error);references+=1;examples+=2*len(y)
            server=states[f'server_{key}'];ci=states[f'controls_{key}'];past=historical[f'gradient_{key}']
            predicted=.4*(server+past-ci)
            np.testing.assert_array_equal(predicted,historical[f'stale_gradient_{key}'])
            true_gradient=utility[f'global_gradient_{key}'];heldout=draws[f'full_update_samples_{key}'][:,4:]
            mean=heldout.mean(1);population=mean.mean(0)
            us=np.einsum('crd,d->cr',heldout,true_gradient);values=us.mean(1);pools=utility[f'pools_{key}']
            scores={name:predicted@d for name,d in directions.items()}
            selections={'random':pools[:,:6]}
            for name,score in scores.items():
                selections[name]=np.stack([np.r_[p[0],p[1:][np.argsort(-score[p[1:]],kind='stable')[:5]]] for p in pools])
            metrics={};coeff={};contributions={};durations={}
            for name,s in selections.items():
                g=values[s].mean(1);t=np.array([times[v] for v in speeds[s].max(1)]);v=mean[s].mean((0,1));rate=float(g.mean()/t.mean())
                metrics[name]=dict(progress_rate=rate,seconds=float(t.mean()),
                    mean_update_cosine_to_uniform=float(v@population/np.linalg.norm(v)/np.linalg.norm(population)))
                if name!='random':
                    d=directions[name]
                    metrics[name].update(direction_cosine=float(d@true_gradient/np.linalg.norm(d)/np.linalg.norm(true_gradient)),
                        score_utility_spearman=float(spearmanr(scores[name],values).statistic))
                coeff[name]=np.bincount(s.ravel(),minlength=30)/(512*6)/t.mean()
                contributions[name]=g;durations[name]=t
            scale=float(np.sqrt(np.mean(np.square(contributions['random']/durations['random']))))
            for name,d in directions.items():
                m=metrics[name];diff=m['progress_rate']-metrics['random']['progress_rate'];dc=coeff[name]-coeff['random']
                assert abs(diff-float(dc@values))<1e-12
                influence=(contributions[name]-m['progress_rate']*durations[name])/durations[name].mean()
                influence-=(contributions['random']-metrics['random']['progress_rate']*durations['random'])/durations['random'].mean()
                m.update(rate_difference=diff,draw_mc_se=float(np.sqrt(np.sum(dc**2*us.var(1,ddof=1)/4))),
                         pool_mc_se=float(influence.std(ddof=1)/np.sqrt(512)))
                arrays[f'direction_{name}_{key}']=d;arrays[f'selected_{name}_{key}']=selections[name]
            rows.append(dict(seed=seed,round=rnd,metrics=metrics,baseline_rms_rate=scale))
            print(json.dumps(dict(seed=seed,round=rnd,covariance_cos=metrics['covariance']['direction_cosine'],
                centroid_cos=metrics['centroid']['direction_cosine'],covariance_rho=metrics['covariance']['score_utility_spearman'],
                covariance_rate_difference=metrics['covariance']['rate_difference'])),flush=True)
    summary=[]
    for seed in (11,22,33):
        rs=[r for r in rows if r['seed']==seed]
        summary.append(dict(seed=seed,covariance_mean_direction_cosine=float(np.mean([r['metrics']['covariance']['direction_cosine'] for r in rs])),
            centroid_mean_direction_cosine=float(np.mean([r['metrics']['centroid']['direction_cosine'] for r in rs])),
            covariance_mean_utility_spearman=float(np.mean([r['metrics']['covariance']['score_utility_spearman'] for r in rs])),
            covariance_normalized_rate_improvement=sum(r['metrics']['covariance']['rate_difference'] for r in rs)/sum(r['baseline_rms_rate'] for r in rs),
            covariance_minus_centroid_rate=sum(r['metrics']['covariance']['progress_rate']-r['metrics']['centroid']['progress_rate'] for r in rs)))
    primary=[r['metrics']['covariance'] for r in rows]
    lower=sum(m['rate_difference'] for m in primary)-1.96*math.sqrt(sum(m['draw_mc_se']**2+m['pool_mc_se']**2 for m in primary))
    passed=(all(r['covariance_mean_direction_cosine']>=.7 and r['covariance_mean_utility_spearman']>=.5 and r['covariance_normalized_rate_improvement']>=.1 for r in summary)
            and sum(r['covariance_minus_centroid_rate']>0 for r in summary)>=2 and sum(m['direction_cosine']>0 for m in primary)>=9 and lower>0)
    np.savez_compressed(rawout,**arrays)
    write_json(output,dict(pass_direction_information=bool(passed),source_commit=source,source_sha256=file_hash(Path(__file__)),inputs=inputs,
        raw_artifact_uri=rawout.relative_to(ROOT).as_posix(),raw_artifact_sha256=file_hash(rawout),rows=rows,summary=summary,
        primary_mc_only_lower95=lower,numpy_torch_gradient_references=references,numpy_torch_max_abs_error=max_error,
        positive_weight_points={name:len(v[1]) for name,v in synthetic.items()},auxiliary_synthetic_forward_backward_examples=examples,
        auxiliary_numpy_gradient_passes=references,auxiliary_torch_gradient_passes=references,
        new_real_training_data_forwards=0,new_sgd_steps=0,new_independent_performance_runs=0,
        formal_once_summary_cost=None,formal_server_cost=None,formal_historical_gradient_feedback_cost=None,
        wall_seconds=time.perf_counter()-start,cpu_seconds=time.process_time()-cpu,
        gate='Fixed covariance-moment primary only: each3 mean gradientcos>=.7, heldout utilitySpearman>=.5, normalized first-order gain>=.1; >=2seed better than centroid; >=9/12 positive gradientcos; pooled conditional MC-only lower95>0; all24 independent NumPy/Torch comparisons maxabs<5e-6. No rank/point/phase/search or switch to centroid. Pass would still require finite-step CE, complete costs and protocol review.',
        limitations='Synthetic summaries match only first two class moments and may lie outside physical feature support. Current aggregate gradient direction is a distinct target from the prior failed per-client four-step prediction; the latter remains failed. Summaries are training-only but not a legal free selector interface: initial collection, upload, synthetic gradient computation, current model exposure and historical full-gradient feedback all require explicit fees. Heldout draws4..7 evaluate fixed scores; no original-data/SGD/F1 rerun. First-order gains and numerical agreement are not Macro-F1 improvements.'))
    print(json.dumps(dict(pass_direction_information=bool(passed),summary=summary,mc_lower95=lower,max_abs_error=max_error)),flush=True)


if __name__=='__main__': main()
