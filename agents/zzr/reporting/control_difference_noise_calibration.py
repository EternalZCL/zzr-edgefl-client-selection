"""Test half the squared past control difference as a fixed noise proxy.

This estimates a second moment, not the failed -1/2 innovation mean forecast.
Equal, independent, stationary control errors motivate the coefficient; real
drift, dependence and changing noise may invalidate it. No fitted scale.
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
    from scipy.stats import spearmanr
    output = ROOT/'agents/zzr/evidence/control-difference-noise-calibration.json'
    if output.exists(): raise FileExistsError('Preserve original calibration')
    source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    uri = Path(__file__).relative_to(ROOT).as_posix()
    assert subprocess.check_output(['git', 'show', source+':'+uri], cwd=ROOT) == Path(__file__).read_bytes()
    evidence = [load_json(ROOT/'agents/zzr/evidence'/name) for name in
                ['full-control-innovation-diagnosis.json', 'prototype-noise-floor-diagnosis.json',
                 'control-staleness-diagnosis.json']]
    for e in evidence:
        assert file_hash(ROOT/e['raw_artifact_uri']) == e['raw_artifact_sha256']
    changes, draws, ages = [np.load(ROOT/e['raw_artifact_uri'], allow_pickle=False) for e in evidence]
    cfg = load_json(ROOT/'configs/benchmark/hapt_v1.json')
    scale = cfg['training']['local_steps']*cfg['training']['initial_learning_rate']
    assert scale == .4
    # Enumerate all independent pairs, not matched or antithetic pairs.
    toy = np.array([[-1., 0.], [1., 0.], [0., -1.], [0., 1.]])
    pair_variance = .5*np.square(toy[:, None, :]-toy[None, :, :]).sum(2).mean()
    assert abs(pair_variance-np.square(toy-toy.mean(0)).sum(1).mean()) < 1e-14
    rows = []; start, cpu = time.perf_counter(), time.process_time()
    for seed in (11, 22, 33):
        for rnd in (25, 50, 75, 100):
            key = f'{seed}_{rnd}'
            prior = next(r for r in evidence[0]['rows'] if r['seed'] == seed and r['round'] == rnd)
            np.testing.assert_array_equal(prior['ages'], ages[f'age_{key}'])
            assert min(prior['ages']) >= 1
            proxy = .5*np.square(changes[f'last_delta_{key}']).sum(1)
            u = draws[f'full_update_samples_{key}']
            target = np.square(u-u.mean(1, keepdims=True)).sum((1, 2))/7/scale**2
            rows.append(dict(seed=seed, round=rnd, proxy_sum=float(proxy.sum()),
                conditional_control_variance_sum=float(target.sum()),
                proxy_to_conditional_variance=float(proxy.sum()/target.sum()),
                across_client_spearman=float(spearmanr(proxy,target).statistic),
                clients=[dict(client=c+1, past_half_squared_control_change=float(proxy[c]),
                              conditional_control_variance=float(target[c]),
                              last_observed_round=rnd-prior['ages'][c]) for c in range(30)]))
    summary = []
    for seed in (11, 22, 33):
        rs = [r for r in rows if r['seed'] == seed]
        summary.append(dict(seed=seed,
            pooled_proxy_to_noise=sum(r['proxy_sum'] for r in rs)/sum(r['conditional_control_variance_sum'] for r in rs),
            mean_across_client_spearman=float(np.mean([r['across_client_spearman'] for r in rs]))))
    passed = (all(.5 <= r['pooled_proxy_to_noise'] <= 2 and r['mean_across_client_spearman'] >= .5 for r in summary)
              and all(.5 <= r['proxy_to_conditional_variance'] <= 2 for r in rows))
    write_json(output, dict(pass_calibration=bool(passed), source_commit=source,
        source_sha256=file_hash(Path(__file__)),
        inputs=[dict(uri=e['raw_artifact_uri'], sha256=e['raw_artifact_sha256']) for e in evidence]
              +[dict(uri='agents/zzr/evidence/full-control-innovation-diagnosis.json',
                     sha256=file_hash(ROOT/'agents/zzr/evidence/full-control-innovation-diagnosis.json'))],
        rows=rows, summary=summary, exact_history_age_checks=12,
        new_sgd_steps=0, new_data_forwards=0, new_independent_performance_runs=0,
        formal_server_feedback_fee=None, wall_seconds=time.perf_counter()-start,
        cpu_seconds=time.process_time()-cpu,
        gate='Fixed 0.5*||last completed control delta||^2: all3 pooled and all12 state total-noise ratios in[.5,2], and all3 mean across-client Spearman>=.5. Same calibration gate as dispersion/K; no coefficient, age, phase, rank or dimension search. Passing would only support further estimator research.',
        limitations='Half-squared difference is unbiased for equal independent stationary control errors, not automatically for SCAFFOLD trajectories. Actual changes also contain gradient drift, dependence and changing noise. Current target variance uses only eight independent diagnostic draws; it is not known exactly. The prior failed mean-prediction gate stays failed regardless of this second-moment result. Historical full controls are internal existing SCAFFOLD state; a selector interface and complete server bookkeeping cost would still have to be implemented and measured. No current unselected data may be accessed by a policy.'))
    print(json.dumps(dict(pass_calibration=bool(passed), summary=summary,
        state_ratio_min=min(r['proxy_to_conditional_variance'] for r in rows),
        state_ratio_max=max(r['proxy_to_conditional_variance'] for r in rows))), flush=True)


if __name__ == '__main__': main()
