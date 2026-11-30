"""Factor historical update error from server-direction error, train-only.

Primary scores use only old selected full-training gradients and current
server controls. Three oracle information cells explain limitations and can
never replace that primary. Current-update oracles use draws0..3; every cell
is evaluated on independent draws4..7. No stream swapping or rank search.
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
    from scipy.stats import spearmanr
    from benchmark.accounting import measure_round_cost
    output=ROOT/'agents/zzr/evidence/utility-information-diagnosis.json'
    rawout=ROOT/'artifacts/zzr-diagnostics/utility-information-v1.npz'
    if output.exists() or rawout.exists(): raise FileExistsError('Preserve original information diagnosis')
    source=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    uri=Path(__file__).relative_to(ROOT).as_posix()
    assert subprocess.check_output(['git','show',source+':'+uri],cwd=ROOT)==Path(__file__).read_bytes()
    inputs=[]
    def remember(uri):
        inputs.append(dict(uri=uri,sha256=file_hash(ROOT/uri)))
        return ROOT/uri
    evidence=[load_json(remember('agents/zzr/evidence/'+name)) for name in
              ['prototype-noise-floor-diagnosis.json','covariance-path-diagnosis.json',
               'empirical-gradient-transport-diagnosis.json','local-gain-utility-diagnosis.json']]
    for e in evidence: assert file_hash(ROOT/e['raw_artifact_uri'])==e['raw_artifact_sha256']
    samples,states,historical,utility_raw=[np.load(remember(e['raw_artifact_uri']),allow_pickle=False) for e in evidence]
    cfg=load_json(remember('configs/benchmark/hapt_v1.json'));cost=load_json(remember('configs/system/cost_model.json'))
    modes=('historical_server','historical_current_gradient','current_update_server','current_update_current_gradient')
    rows,arrays=[],{}
    start,cpu=time.perf_counter(),time.process_time()
    for index,seed in enumerate((11,22,33),1):
        folder=f'artifacts/zzr-r27-phased-forecast-v1-{index:03d}'
        summary=load_json(remember(folder+'/summary.json'))
        log=json.loads(remember(folder+'/rounds.jsonl').read_text().splitlines()[0])
        speeds=np.array([summary['speed_multipliers'][str(c)] for c in range(1,31)])
        def duration(s):
            effective=dict(cost)
            effective['server_round_seconds']+=cost['scaffold_server_extra_seconds']+cost['selector_seconds']['uniform']
            effective['reference_train_step_seconds']=cost['scaffold_train_step_seconds']
            return measure_round_cost(cfg,[SimpleNamespace(client_id=i,compute_time_multiplier=s) for i in range(6)],
                {i:(log['down_bytes']//6,log['up_bytes']//6) for i in range(6)},effective)['sim_seconds']
        time_by_speed={s:duration(s) for s in (1,4,16)}
        assert abs(time_by_speed[max(speeds[c-1] for c in log['selected_clients'])]-log['sim_seconds_used'])<1e-12
        for rnd in (25,50,75,100):
            key=f'{seed}_{rnd}';u=samples[f'full_update_samples_{key}']
            assert u.shape==(30,8,3526)
            construction=u[:,:4].mean(1)
            heldout=u[:,4:];mean=heldout.mean(1);population=mean.mean(0)
            server=states[f'server_{key}'];ci=states[f'controls_{key}']
            old_gradient=historical[f'gradient_{key}']
            predicted=.4*(server+old_gradient-ci)
            np.testing.assert_array_equal(predicted,historical[f'stale_gradient_{key}'])
            gradient=utility_raw[f'global_gradient_{key}']
            values=np.einsum('crd,d->cr',heldout,gradient);true_utility=values.mean(1)
            np.testing.assert_array_equal(values,utility_raw[f'utility_samples_{key}'][:,4:])
            scores=dict(historical_server=predicted@server,historical_current_gradient=predicted@gradient,
                        current_update_server=construction@server,current_update_current_gradient=construction@gradient,
                        rms=utility_raw[f'historical_rms_{key}'])
            pools=utility_raw[f'pools_{key}']
            assert pools.shape==(512,12) and all(len(set(p))==12 for p in pools)
            selections={'random':pools[:,:6]}
            for name,score in scores.items():
                selections[name]=np.stack([np.r_[p[0],p[1:][np.argsort(-score[p[1:]],kind='stable')[:5]]] for p in pools])
            metrics={};coefficients={};progress={};durations={}
            for name,s in selections.items():
                g=true_utility[s].mean(1);t=np.array([time_by_speed[speed] for speed in speeds[s].max(1)])
                v=mean[s].mean((0,1));rate=float(g.mean()/t.mean())
                metrics[name]=dict(progress_rate=rate,expected_seconds=float(t.mean()),
                    conditional_mean_cosine=float(v@population/np.linalg.norm(v)/np.linalg.norm(population)),
                    score_to_heldout_utility_spearman=float(spearmanr(scores[name],true_utility).statistic) if name!='random' else None)
                coefficients[name]=np.bincount(s.ravel(),minlength=30)/(512*6)/t.mean()
                progress[name]=g;durations[name]=t
                arrays[f'selected_{name}_{key}']=s
            scale=float(np.sqrt(np.mean(np.square(progress['random']/durations['random']))))
            for name in scores:
                metric=metrics[name];diff=metric['progress_rate']-metrics['random']['progress_rate']
                coef=coefficients[name]-coefficients['random']
                assert abs(diff-float(coef@true_utility))<1e-12
                draw_se=float(np.sqrt(np.sum(coef**2*values.var(1,ddof=1)/4)))
                influence=(progress[name]-metric['progress_rate']*durations[name])/durations[name].mean()
                influence-=(progress['random']-metrics['random']['progress_rate']*durations['random'])/durations['random'].mean()
                metric.update(rate_difference=diff,draw_mc_se=draw_se,pool_mc_se=float(influence.std(ddof=1)/np.sqrt(512)))
                arrays[f'score_{name}_{key}']=scores[name]
            direction_cosine=float(server@gradient/np.linalg.norm(server)/np.linalg.norm(gradient))
            row=dict(seed=seed,round=rnd,metrics=metrics,baseline_rms_rate=scale,server_to_current_gradient_cosine=direction_cosine)
            rows.append(row)
            arrays[f'pools_{key}']=pools;arrays[f'heldout_utility_{key}']=values
            print(json.dumps(dict(seed=seed,round=rnd,server_direction_cosine=direction_cosine,
                primary_rho=metrics['historical_server']['score_to_heldout_utility_spearman'],
                primary_rate_difference=metrics['historical_server']['rate_difference'])),flush=True)
    summary=[]
    for seed in (11,22,33):
        rs=[r for r in rows if r['seed']==seed];metrics={}
        for name in modes:
            metrics[name]=dict(mean_utility_spearman=float(np.mean([r['metrics'][name]['score_to_heldout_utility_spearman'] for r in rs])),
                normalized_rate_improvement=sum(r['metrics'][name]['rate_difference'] for r in rs)/sum(r['baseline_rms_rate'] for r in rs),
                versus_rms_rate=sum(r['metrics'][name]['progress_rate']-r['metrics']['rms']['progress_rate'] for r in rs))
        summary.append(dict(seed=seed,metrics=metrics,mean_server_direction_cosine=float(np.mean([r['server_to_current_gradient_cosine'] for r in rs]))))
    primary=[r['metrics']['historical_server'] for r in rows]
    lower=sum(m['rate_difference'] for m in primary)-1.96*math.sqrt(sum(m['draw_mc_se']**2+m['pool_mc_se']**2 for m in primary))
    sm=[r['metrics']['historical_server'] for r in summary]
    passed=(all(m['mean_utility_spearman']>=.5 and m['normalized_rate_improvement']>=.1 for m in sm)
            and sum(m['versus_rms_rate']>0 for m in sm)>=2
            and all(m['conditional_mean_cosine']>=.95 for m in primary)
            and sum(m['rate_difference']>0 for m in primary)>=9 and lower>0)
    np.savez_compressed(rawout,**arrays)
    write_json(output,dict(pass_primary_optimistic_utility=bool(passed),source_commit=source,source_sha256=file_hash(Path(__file__)),
        inputs=inputs,raw_artifact_uri=rawout.relative_to(ROOT).as_posix(),raw_artifact_sha256=file_hash(rawout),
        rows=rows,summary=summary,primary_mc_only_lower95=lower,
        oracle_construction_draws=[0,1,2,3],all_cell_evaluation_draws=[4,5,6,7],
        new_sgd_steps=0,new_data_forwards=0,new_independent_performance_runs=0,
        formal_extra_local_cost=None,formal_extra_server_cost=None,
        wall_seconds=time.perf_counter()-start,cpu_seconds=time.process_time()-cpu,
        gate='Primary historical_server only: all3 mean heldout utilitySpearman>=.5 and normalized rate improvement>=.1; >=2/3 better than RMS; all12 mean-directioncos>=.95; >=9/12 positive rate differences; pooled conditional MC-only lower95>0. Fixed pool12 randomanchor+top5. Oracle cells cannot replace primary. All new costs omitted optimistically.',
        limitations='Four construction and four evaluation update draws estimate conditional means noisily. Oracle information cells are not deployable; their intervals are conditional on the fixed construction draws and omit oracle-fit uncertainty. First-order train-CE utility is not finite-step loss or Macro-F1. The primary also needs paid full-gradient feedback/current-server exposure, not yet implemented. Apparent oracle changes are descriptive factor substitutions, not additive causal percentages. No swapping stream halves, new seed, protocol, primary, or independent-data evaluation.'))
    print(json.dumps(dict(pass_primary_optimistic_utility=bool(passed),summary=summary,mc_lower95=lower)),flush=True)


if __name__=='__main__': main()
