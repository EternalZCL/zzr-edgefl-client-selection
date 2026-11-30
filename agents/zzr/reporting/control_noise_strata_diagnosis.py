"""Optimistic unbiased stratification check using the calibrated noise proxy.

Equal inclusion fixes the expected within-client noise. Any gain must come
from representative conditional means or duration, not merely lower selected
noise. New server work is deliberately omitted as a feasibility lower cost.
"""
import itertools
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import file_hash, load_json
from flbench.research import write_json
from agents.zzr.reporting.one_round_cooldown_diagnosis import inclusions, update_mse


def main():
    configure_cpu_runtime(ROOT, 11)
    import numpy as np
    from benchmark.accounting import measure_round_cost
    output = ROOT/'agents/zzr/evidence/control-noise-strata-diagnosis.json'
    if output.exists(): raise FileExistsError('Preserve original noise-strata diagnosis')
    source = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    source_uris = [Path(__file__).relative_to(ROOT).as_posix(),
                   'agents/zzr/reporting/one_round_cooldown_diagnosis.py', 'benchmark/accounting.py']
    sources = {}
    for uri in source_uris:
        blob = subprocess.check_output(['git','show',source+':'+uri],cwd=ROOT)
        assert (ROOT/uri).read_bytes() in (blob, blob.replace(b'\n',b'\r\n'))
        sources[uri] = file_hash(ROOT/uri)
    inputs = []
    def remember(uri):
        inputs.append(dict(uri=uri,sha256=file_hash(ROOT/uri)))
        return ROOT/uri
    calibration = load_json(remember('agents/zzr/evidence/control-difference-noise-calibration.json'))
    assert calibration['pass_calibration']
    ne = load_json(remember('agents/zzr/evidence/prototype-noise-floor-diagnosis.json'))
    he = load_json(remember('agents/zzr/evidence/gradient-noise-diagnosis.json'))
    for e in (ne,he): assert file_hash(ROOT/e['raw_artifact_uri']) == e['raw_artifact_sha256']
    samples = np.load(remember(ne['raw_artifact_uri']),allow_pickle=False)
    history = load_json(remember(he['raw_artifact_uri']))
    cfg = load_json(remember('configs/benchmark/hapt_v1.json'))
    cost = load_json(remember('configs/system/cost_model.json'))

    def stratified_inclusions(groups):
        n = groups.size; k,m = groups.shape
        p = np.full(n,1/m); pair = np.full((n,n),1/m**2)
        for group in groups: pair[np.ix_(group,group)] = 0.
        np.fill_diagonal(pair,p)
        np.testing.assert_allclose(pair.sum(1),k*p,atol=1e-14)
        return p,pair

    toy = np.arange(6).reshape(3,2)
    p,pair = stratified_inclusions(toy)
    selections = list(itertools.product(*toy))
    incidence = np.zeros((len(selections),6))
    for i,s in enumerate(selections): incidence[i,list(s)] = 1
    np.testing.assert_array_equal(incidence.mean(0),p)
    np.testing.assert_array_equal(incidence.T@incidence/len(selections),pair)
    # Every client is included with k/N; average local noise is invariant.
    noise = np.arange(1.,7.)
    assert abs(np.mean([noise[list(s)].sum()/9 for s in selections])-noise.sum()/18) < 1e-14
    rows = []; start,cpu = time.perf_counter(),time.process_time()
    for index,seed in enumerate((11,22,33),1):
        folder = f'artifacts/zzr-r27-phased-forecast-v1-{index:03d}'
        summary = load_json(remember(folder+'/summary.json'))
        logs = [json.loads(s) for s in remember(folder+'/rounds.jsonl').read_text().splitlines()]
        speed = np.array([summary['speed_multipliers'][str(c)] for c in range(1,31)])
        log = logs[0]
        def duration(s):
            effective = dict(cost)
            effective['server_round_seconds'] += cost['scaffold_server_extra_seconds']+cost['selector_seconds']['uniform']
            effective['reference_train_step_seconds'] = cost['scaffold_train_step_seconds']
            clients = [SimpleNamespace(client_id=i,compute_time_multiplier=s) for i in range(6)]
            return measure_round_cost(cfg,clients,{i:(log['down_bytes']//6,log['up_bytes']//6) for i in range(6)},effective)['sim_seconds']
        assert abs(duration(max(speed[c-1] for c in log['selected_clients']))-log['sim_seconds_used']) < 1e-12
        uniform_time = 0.;previous = 0.
        for s in (1,4,16):
            cumulative = math.comb(int(sum(speed<=s)),6)/math.comb(30,6)
            uniform_time += (cumulative-previous)*duration(s); previous = cumulative
        observations = next(r['observations'] for r in history['rows'] if r['seed']==seed)
        for rnd in (25,50,75,100):
            prior = next(r for r in calibration['rows'] if r['seed']==seed and r['round']==rnd)
            proxy = np.array([c['past_half_squared_control_change'] for c in prior['clients']])
            latest = {}
            for item in observations:
                if item['round']<rnd: latest[item['client']] = item
            assert all(rnd-latest[c+1]['round']==rnd-prior['clients'][c]['last_observed_round'] for c in range(30))
            rms = np.array([latest[c]['rms_loss'] for c in range(1,31)])
            shuffled = list(range(30)); random.Random(20261130+seed*1000+rnd).shuffle(shuffled)
            groups = dict(noise=np.argsort(proxy,kind='stable').reshape(6,5),
                          rms=np.argsort(rms,kind='stable').reshape(6,5),random=np.array(shuffled).reshape(6,5))
            draws = samples[f'full_update_samples_{seed}_{rnd}']
            baseline = update_mse(draws,*inclusions(30,list(range(30)),6),6)
            baseline.update(expected_seconds=uniform_time,variance_times_seconds=baseline['total_mse']*uniform_time)
            metrics = dict(uniform=baseline)
            for name,gs in groups.items():
                p,pair = stratified_inclusions(gs)
                metric = update_mse(draws,p,pair,6)
                assert abs(metric['local_noise']-baseline['local_noise']) < 1e-12
                seconds = 0.;previous = 0.
                for s in (1,4,16):
                    cumulative = float(np.prod((speed[gs]<=s).mean(1)))
                    seconds += (cumulative-previous)*duration(s);previous = cumulative
                # Exact enumeration verifies the speed distribution too.
                maxima = speed[np.array(list(itertools.product(*gs)))].max(1)
                direct = sum(float(np.mean(maxima==s))*duration(s) for s in (1,4,16))
                assert abs(direct-seconds) < 1e-12
                metric.update(expected_seconds=seconds,variance_times_seconds=metric['total_mse']*seconds)
                metrics[name] = metric
            rows.append(dict(seed=seed,round=rnd,metrics=metrics,
                groups={name:g.tolist() for name,g in groups.items()},
                noise_to_uniform=metrics['noise']['variance_times_seconds']/baseline['variance_times_seconds'],
                noise_to_rms=metrics['noise']['variance_times_seconds']/metrics['rms']['variance_times_seconds']))
    summary = []
    for seed in (11,22,33):
        rs = [r for r in rows if r['seed']==seed]
        totals = {m:sum(r['metrics'][m]['variance_times_seconds'] for r in rs) for m in ('uniform','noise','rms','random')}
        summary.append(dict(seed=seed,noise_to_uniform=totals['noise']/totals['uniform'],
                            noise_to_rms=totals['noise']/totals['rms'],noise_to_random=totals['noise']/totals['random']))
    passed = (all(r['noise_to_uniform']<=.9 and r['noise_to_rms']<=.95 for r in summary)
              and sum(r['noise_to_uniform']<1 for r in rows)>=9)
    write_json(output,dict(pass_optimistic_feasibility=bool(passed),source_commit=source,source_hashes=sources,
        inputs=inputs,rows=rows,summary=summary,all_client_marginals=.2,local_noise_invariance_checks=36,
        full_speed_enumeration_checks=36,new_sgd_steps=0,new_data_forwards=0,new_independent_performance_runs=0,
        formal_new_server_cost=None,wall_seconds=time.perf_counter()-start,cpu_seconds=time.process_time()-cpu,
        gate='Primary fixed6 strata x5 clients, uniform1 perstratum: each3 pooled full variance*time<=.9 uniform and<=.95 historicalRMS; at least9/12 uniform wins. All new extraction/cache/sort/copy costs omitted optimistically. Failure stops this fixed noise-strata candidate, no strata/count/coefficient search.',
        limitations='Uniform1/5 marginal preserves the conditional mean and makes expected within-client minibatch noise identical for every tested grouping. Noise calibration alone cannot lower it; possible gains are between-client means and duration only. Finite8-draw between variance correction is retained without clipping. Uniform overhead is inherited only as a lower cost reference; additional server work is unknown, not free deployment. No new F1, trajectory, or independent-data evidence.'))
    print(json.dumps(dict(pass_optimistic_feasibility=bool(passed),summary=summary,
                          uniform_wins=sum(r['noise_to_uniform']<1 for r in rows))),flush=True)


if __name__=='__main__': main()
