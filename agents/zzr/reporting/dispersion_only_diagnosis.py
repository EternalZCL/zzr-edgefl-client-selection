"""Does historical gradient dispersion alone predict useful low-noise cohorts?

Compare with the earlier failed signal/dispersion score using the same pool12.
Current updates evaluate the ranking; they never determine it.
"""
import itertools
import json
import math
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
from agents.zzr.reporting.forecast_utility_diagnosis import rank_inclusions
from agents.zzr.reporting.one_round_cooldown_diagnosis import inclusions, update_mse


def main():
    configure_cpu_runtime(ROOT, 11)
    import numpy as np
    from scipy.stats import spearmanr
    from benchmark.accounting import measure_round_cost
    output = ROOT/'agents/zzr/evidence/dispersion-only-diagnosis.json'
    if output.exists():
        raise FileExistsError('Preserve original diagnosis')
    source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    sources, inputs = [], []
    # Exhaust all 2^(3*2) samples of a known heteroscedastic distribution.
    # This checks the finite-MC correction against an independent exact target.
    means = np.array([[1., 2.], [2., -1.], [-3., .5]])
    amplitudes = np.array([1., 2., 3.])
    for allowed in [[0, 1, 2], [1, 2]]:
        inc = inclusions(3, allowed, 2)
        truth = np.mean([np.square(means[list(g)].mean(0)-means.mean(0)).sum()
                         + np.square(amplitudes[list(g)]).sum()/4
                         for g in itertools.combinations(allowed, 2)])
        estimates = []
        for signs in itertools.product([-1., 1.], repeat=6):
            draws = np.repeat(means[:, None, :], 2, axis=1)
            draws[:, :, 0] += np.array(signs).reshape(3, 2)*amplitudes[:, None]
            estimates.append(update_mse(draws, *inc, 2)['total_mse'])
        assert abs(float(np.mean(estimates))-truth) < 1e-12
    for name in ['dispersion_only_diagnosis.py', 'one_round_cooldown_diagnosis.py', 'forecast_utility_diagnosis.py', 'control_noise_calibration_diagnosis.py']:
        path = ROOT/'agents/zzr/reporting'/name
        uri = path.relative_to(ROOT).as_posix()
        assert subprocess.check_output(['git', 'show', source+':'+uri], cwd=ROOT) == path.read_bytes()
        sources.append({'uri': uri, 'sha256': file_hash(path)})
    def remember(path):
        inputs.append({'uri': path.relative_to(ROOT).as_posix(), 'sha256': file_hash(path)})
        return path
    old = load_json(remember(ROOT/'agents/zzr/evidence/gradient-noise-diagnosis.json'))
    mc = load_json(remember(ROOT/'agents/zzr/evidence/prototype-noise-floor-diagnosis.json'))
    for evidence in [old, mc]:
        assert file_hash(ROOT/evidence['raw_artifact_uri']) == evidence['raw_artifact_sha256']
        remember(ROOT/evidence['raw_artifact_uri'])
    history = load_json(ROOT/old['raw_artifact_uri'])
    samples = np.load(ROOT/mc['raw_artifact_uri'], allow_pickle=False)
    cfg = load_json(remember(ROOT/'configs/benchmark/hapt_v1.json'))
    cost = load_json(remember(ROOT/'configs/system/cost_model.json'))
    fee = load_json(remember(ROOT/'agents/zzr/evidence/gradient-moments-cost-v1.json'))
    assert fee['cost_units'] == 50 and fee['local_cost_units'] == 4
    p, pair = rank_inclusions()
    groups = np.array(list(itertools.combinations(range(24), 6)))
    weights = np.array([math.comb(29-int(g[-1]), 6)/math.comb(30, 12) for g in groups])
    assert abs(weights.sum()-1) < 1e-12
    counts = np.zeros(30)
    for col in range(6):
        np.add.at(counts, groups[:, col], weights)
    np.testing.assert_allclose(counts, p, atol=1e-11, rtol=0)
    start, cpu = time.perf_counter(), time.process_time()
    rows = []
    for index, seed in enumerate((11, 22, 33), 1):
        folder = ROOT/'artifacts'/f'zzr-r27-phased-forecast-v1-{index:03d}'
        logs = [json.loads(x) for x in remember(folder/'rounds.jsonl').read_text().splitlines()]
        summary = load_json(remember(folder/'summary.json'))
        speed = np.array([summary['speed_multipliers'][str(i)] for i in range(1, 31)])
        paid_folder = ROOT/'artifacts'/f'zzr-r20-gradient-moments-v1-{index+6:03d}'
        paid_log = [json.loads(x) for x in remember(paid_folder/'rounds.jsonl').read_text().splitlines()][0]
        baseline_log = logs[0]
        def duration(s, paid):
            log = paid_log if paid else baseline_log
            effective = dict(cost)
            effective['server_round_seconds'] += cost['scaffold_server_extra_seconds'] + (fee['charged_seconds'] if paid else cost['selector_seconds']['uniform'])
            effective['reference_train_step_seconds'] = cost['scaffold_train_step_seconds'] + (fee['local_step_charged_seconds'] if paid else 0)
            clients = [SimpleNamespace(client_id=i, compute_time_multiplier=s) for i in range(6)]
            messages = {i: (log['down_bytes']//6, log['up_bytes']//6) for i in range(6)}
            return measure_round_cost(cfg, clients, messages, effective)['sim_seconds']
        for paid, log in [(False, baseline_log), (True, paid_log)]:
            actual = max(speed[c-1] for c in log['selected_clients'])
            assert abs(duration(actual, paid)-log['sim_seconds_used']) < 1e-12
        uniform_time = 0.
        prev = 0.
        for s in [1, 4, 16]:
            probability = math.comb(int(sum(speed<=s)), 6)/math.comb(30, 6)
            uniform_time += (probability-prev)*duration(s, False)
            prev = probability
        observations = next(r['observations'] for r in history['rows'] if r['seed']==seed)
        for rnd, log in enumerate(logs, 1):
            assert set(x['client'] for x in observations if x['round']==rnd) == set(log['selected_clients'])
        for rnd in [25, 50, 75, 100]:
            cache = {}
            for row in observations:
                if row['round'] < rnd:
                    cache[row['client']] = row
            assert len(cache)==30
            dispersion = np.array([cache[i]['variance'] for i in range(1, 31)])
            signal = np.array([cache[i]['corrected_mean_squared_norm'] for i in range(1, 31)])
            assert np.all(dispersion>0) and len(np.unique(dispersion))==30
            draws = samples[f'full_update_samples_{seed}_{rnd}']
            mean = draws.mean(1)
            within = np.square(draws-mean[:, None, :]).sum((1, 2))/7
            population = mean.mean(0)
            baseline = update_mse(draws, *inclusions(30, list(range(30)), 6), 6)
            modes = {}
            for name, score in [('low_dispersion', -dispersion), ('high_consistency', signal/dispersion), ('high_dispersion', dispersion)]:
                order = np.argsort(-score, kind='stable')
                expected = p@mean[order]/6
                cosine = float(population@expected/np.linalg.norm(population)/np.linalg.norm(expected))
                progress = float(population@expected/(population@population))
                maximum = speed[order][groups].max(1)
                seconds = sum(float(weights[maximum==s].sum())*duration(s, True) for s in [1, 4, 16])
                mse = update_mse(draws[order], p, pair, 6)
                modes[name] = {**mse, 'expected_reference_paid_seconds': seconds,
                    'mse_times_seconds': mse['total_mse']*seconds,
                    'paid_mse_time_to_uniform': mse['total_mse']*seconds/(baseline['total_mse']*uniform_time),
                    'conditional_mean_cosine': cosine, 'directional_progress_to_uniform': progress,
                    'progress_per_second_to_uniform': progress*uniform_time/seconds,
                    'within_noise_ratio': mse['local_noise']/baseline['local_noise']}
            result = {'seed': seed, 'round': rnd,
                'historical_dispersion_current_update_variance_spearman': float(spearmanr(dispersion, within).statistic),
                'uniform_mse_times_seconds': baseline['total_mse']*uniform_time, 'modes': modes}
            rows.append(result)
            print(json.dumps({'seed': seed, 'round': rnd, 'primary': modes['low_dispersion']}), flush=True)
    summary = []
    for seed in [11, 22, 33]:
        rs = [r for r in rows if r['seed']==seed]
        summary.append({'seed': seed, 'modes': {name: {
            'pooled_mse_time_ratio': sum(r['modes'][name]['mse_times_seconds'] for r in rs)/sum(r['uniform_mse_times_seconds'] for r in rs),
            'mean_progress_per_second_ratio': float(np.mean([r['modes'][name]['progress_per_second_to_uniform'] for r in rs]))}
            for name in ['low_dispersion', 'high_consistency', 'high_dispersion']}})
    passed = (all(r['modes']['low_dispersion']['pooled_mse_time_ratio'] <= .8 and r['modes']['low_dispersion']['mean_progress_per_second_ratio'] >= .95 for r in summary)
              and all(r['modes']['low_dispersion']['conditional_mean_cosine'] >= .95 for r in rows)
              and sum(r['modes']['low_dispersion']['paid_mse_time_to_uniform'] < 1 for r in rows)>=9)
    write_json(output, {'pass': bool(passed), 'source_commit': source, 'sources': sources, 'inputs': inputs,
        'rows': rows, 'summary': summary, 'exact_rank_probability_enumeration_verified': True,
        'exact_finite_mc_mse_correction_verified': True,
        'reference_cost_reconstruction_checks': 6, 'canonical_history_cohort_checks': len(history['rows']),
        'new_training_steps': 0, 'new_data_forwards': 0, 'new_independent_performance_runs': 0,
        'new_selector_measured_fee': None, 'reference_server_units': 50, 'reference_local_units_per_step': 4,
        'wall_seconds': time.perf_counter()-start, 'cpu_seconds': time.process_time()-cpu,
        'gate': 'Primary low-dispersion only: all3 pooled MSE*time/unpaid uniform<=.8 and mean progress/time ratio>=.95; all12 conditional mean cosines>=.95; >=9/12 paid MSE*time ratios<1. No score/pool/threshold/phase search.',
        'limitations': 'Historical four-step gradient dispersion includes local parameter drift, not fixed-model pure noise. Actual fresh update variance uses existing eight independent diagnostic draws and unbiased moment correction; directional cosine/progress are finite-MC proxies. Scores are old selected-only observations; current real updates never rank clients. The earlier50 server/4 per-local-step plus real128 extra bytes/client is reference pricing only, not a newly measured implementation. Even a passed gate requires current complete fee measurement and formal canonical F1 comparison. No confidence claim about independent data.'})
    print(json.dumps({'pass': bool(passed), 'summary': summary}), flush=True)


if __name__ == '__main__':
    main()
