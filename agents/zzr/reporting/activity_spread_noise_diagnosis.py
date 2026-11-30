"""Check the noise interpretation of an exploratory low-spread control.

This cannot replace the failed high-spread primary or promote its opposite.
Exact inclusion moments and duration separate reduced local noise from a
shifted mean update, using only existing conditional training-update samples.
"""
import itertools
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import file_hash, load_json
from flbench.research import write_json


def choose(n, k):
    return math.comb(n, k) if 0 <= k <= n else 0


def rank_moments(n, pool, selected):
    """Uniform anchor plus best selected-1 ranks among pool-1 others."""
    import numpy as np
    def cdf_single(better):
        return sum(choose(better, j) * choose(n - 2 - better, pool - 2 - j)
                   for j in range(selected - 1)) / choose(n - 2, pool - 2)
    def cdf_pair(better):
        return sum(choose(better, j) * choose(n - 3 - better, pool - 3 - j)
                   for j in range(selected - 2)) / choose(n - 3, pool - 3)
    p = np.zeros(n)
    joint = np.zeros((n, n))
    for r in range(n):
        p[r] = 1 / n + (pool - 1) / (n * (n - 1)) * (
            r * cdf_single(r - 1) + (n - 1 - r) * cdf_single(r))
        joint[r, r] = p[r]
    for i in range(n):
        for j in range(i + 1, n):
            value = (pool - 1) / (n * (n - 1)) * (cdf_single(j - 1) + cdf_single(i))
            value += (pool - 1) * (pool - 2) / (n * (n - 1) * (n - 2)) * (
                (j - 1) * cdf_pair(j - 2) + (n - 1 - j) * cdf_pair(j - 1))
            joint[i, j] = joint[j, i] = value
    np.testing.assert_allclose(p.sum(), selected, atol=1e-13, rtol=0)
    np.testing.assert_allclose(joint.sum(1), selected * p, atol=1e-13, rtol=0)
    return p, joint


def max_cdf(ordered_device_seconds, threshold, pool, selected):
    """Count all possible pools without enumerating C(N-1,pool-1)."""
    n = len(ordered_device_seconds)
    accepted = 0
    for anchor in range(n):
        if ordered_device_seconds[anchor] > threshold:
            continue
        dp = [0] * pool
        dp[0] = 1
        for client in range(n):
            if client == anchor:
                continue
            for already in range(pool - 2, -1, -1):
                if already >= selected - 1 or ordered_device_seconds[client] <= threshold:
                    dp[already + 1] += dp[already]
        accepted += dp[pool - 1]
    return accepted / (n * choose(n - 1, pool - 1))


def verify_enumeration():
    import numpy as np
    n, pool, selected = 8, 5, 3
    p, joint = rank_moments(n, pool, selected)
    exact = np.zeros(n)
    exact_pair = np.zeros((n, n))
    speed = np.array([1., 4., 16., 4., 1., 16., 1., 4.])
    maxima = []
    for anchor in range(n):
        for rest in itertools.combinations([c for c in range(n) if c != anchor], pool - 1):
            cohort = [anchor, *sorted(rest)[:selected - 1]]
            exact[cohort] += 1
            exact_pair[np.ix_(cohort, cohort)] += 1
            maxima.append(max(speed[cohort]))
    np.testing.assert_allclose(exact / len(maxima), p, atol=1e-14, rtol=0)
    np.testing.assert_allclose(exact_pair / len(maxima), joint, atol=1e-14, rtol=0)
    for threshold in (1., 4., 16.):
        assert abs(max_cdf(speed, threshold, pool, selected) - np.mean(np.array(maxima) <= threshold)) < 1e-14
    return len(maxima)


def main():
    configure_cpu_runtime(ROOT, 11)
    import numpy as np
    from scipy.stats import spearmanr
    output = ROOT / 'agents/zzr/evidence/activity-spread-noise-diagnosis.json'
    rawout = ROOT / 'artifacts/zzr-diagnostics/activity-spread-noise-v1.npz'
    if output.exists() or rawout.exists():
        raise FileExistsError('Retain original noise interpretation result')
    source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    uri = Path(__file__).relative_to(ROOT).as_posix()
    assert subprocess.check_output(['git', 'show', source + ':' + uri], cwd=ROOT) == Path(__file__).read_bytes()
    enumeration = verify_enumeration()
    inputs = []

    def remember(uri):
        inputs.append(dict(uri=uri, sha256=file_hash(ROOT / uri)))
        return ROOT / uri

    raws = {}
    for name in ('activity-spread-transfer-diagnosis', 'prototype-noise-floor-diagnosis', 'sequential-anchor-feasibility'):
        e = load_json(remember('agents/zzr/evidence/' + name + '.json'))
        assert file_hash(ROOT / e['raw_artifact_uri']) == e['raw_artifact_sha256']
        raws[name] = np.load(remember(e['raw_artifact_uri']), allow_pickle=False)
    cost = load_json(remember('configs/system/cost_model.json'))
    overhead = cost['server_round_seconds'] + cost['scaffold_server_extra_seconds'] + cost['selector_seconds']['uniform']
    spread = raws['activity-spread-transfer-diagnosis']['activity_spread']
    p, joint = rank_moments(30, 12, 6)
    up = np.full(30, .2)
    uj = np.full((30, 30), 6 * 5 / (30 * 29))
    np.fill_diagonal(uj, .2)
    rows, arrays = [], {'rank_inclusion': p, 'rank_joint_inclusion': joint, 'activity_spread': spread}
    for seed in (11, 22, 33):
        for rnd in (25, 50, 75, 100):
            key = f'{seed}_{rnd}'
            sample = raws['prototype-noise-floor-diagnosis']['full_update_samples_' + key]
            assert sample.shape == (30, 8, 3526)
            mean = sample.mean(1)
            noise = sample.var(1, ddof=1).sum(1)
            population = mean.mean(0)
            gram = mean @ mean.T
            device = raws['sequential-anchor-feasibility']['device_seconds_' + key]
            modes = {}
            for mode in ('uniform', 'low_spread', 'high_spread'):
                if mode == 'uniform':
                    inclusion, pair = up, uj
                    times, previous = 0., 0.
                    for value in sorted(set(device)):
                        cdf = choose(int(np.sum(device <= value)), 6) / choose(30, 6)
                        times += (cdf - previous) * (overhead + value)
                        previous = cdf
                else:
                    order = np.argsort(spread if mode == 'low_spread' else -spread, kind='stable')
                    inclusion = np.empty(30)
                    inclusion[order] = p
                    pair = np.empty((30, 30))
                    pair[np.ix_(order, order)] = joint
                    times, previous = 0., 0.
                    for value in sorted(set(device)):
                        cdf = max_cdf(device[order], value, 12, 6)
                        assert previous <= cdf <= 1.
                        times += (cdf - previous) * (overhead + value)
                        previous = cdf
                assert previous == 1.
                # Exact conditional local-noise expectation plus an unbiased
                # finite-MC correction for estimated means in the design term.
                weights = inclusion / 6
                average = weights @ mean
                local_variance = float(inclusion @ noise / 36)
                design_matrix = pair / 36 - np.outer(weights, weights)
                design_raw = float(np.sum(design_matrix * gram))
                design_correction = float(np.diag(design_matrix) @ noise / 8)
                bias_coeff = weights - 1 / 30
                bias_raw = float(np.square(average - population).sum())
                bias_correction = float(np.square(bias_coeff) @ noise / 8)
                mse = local_variance + design_raw - design_correction + bias_raw - bias_correction
                # Independent direct quadratic form around the population mean.
                q = np.full(30, 1 / 30)
                direct = pair / 36 - np.outer(weights, q) - np.outer(q, weights) + np.outer(q, q)
                direct_mse = float(np.sum(direct * gram) - np.diag(direct) @ noise / 8 + local_variance)
                assert abs(mse - direct_mse) < 1e-11
                modes[mode] = dict(expected_seconds=float(times), local_noise=local_variance,
                    observed_design_variance=design_raw, mc_bias_in_design=design_correction,
                    unbiased_design_variance=design_raw-design_correction,
                    observed_squared_mean_shift=bias_raw, mc_bias_in_mean_shift=bias_correction,
                    unbiased_squared_mean_shift=bias_raw-bias_correction,
                    unbiased_total_mse_to_uniform_mean=mse,
                    observed_mean_update_cosine=float(average @ population / np.linalg.norm(average) / np.linalg.norm(population)))
                arrays[f'inclusion_{mode}_{key}'] = inclusion
            reference = modes['uniform']
            for mode in ('low_spread', 'high_spread'):
                m = modes[mode]
                m['local_noise_times_time_ratio'] = m['local_noise'] * m['expected_seconds'] / (reference['local_noise'] * reference['expected_seconds'])
                m['total_mse_times_time_ratio'] = m['unbiased_total_mse_to_uniform_mean'] * m['expected_seconds'] / (reference['unbiased_total_mse_to_uniform_mean'] * reference['expected_seconds'])
            row = dict(seed=seed, round=rnd, spread_noise_spearman=float(spearmanr(spread, noise).statistic), metrics=modes)
            rows.append(row)
            arrays['noise_' + key] = noise
            print(json.dumps(dict(seed=seed, round=rnd, rho=row['spread_noise_spearman'], low=modes['low_spread'])), flush=True)
    summary = []
    for seed in (11, 22, 33):
        rs = [r for r in rows if r['seed'] == seed]
        summary.append(dict(seed=seed, mean_spread_noise_spearman=float(np.mean([r['spread_noise_spearman'] for r in rs])),
            mean_low_noise_time_ratio=float(np.mean([r['metrics']['low_spread']['local_noise_times_time_ratio'] for r in rs])),
            mean_low_total_mse_time_ratio=float(np.mean([r['metrics']['low_spread']['total_mse_times_time_ratio'] for r in rs])),
            minimum_observed_mean_update_cosine=float(min(r['metrics']['low_spread']['observed_mean_update_cosine'] for r in rs))))
    passed = all(s['mean_spread_noise_spearman'] >= .5 and s['mean_low_noise_time_ratio'] <= .9
                 and s['mean_low_total_mse_time_ratio'] <= 1 and s['minimum_observed_mean_update_cosine'] >= .95 for s in summary)
    np.savez_compressed(rawout, **arrays)
    result = dict(pass_noise_interpretation=bool(passed), source_commit=source, source_sha256=file_hash(Path(__file__)), inputs=inputs,
        raw_artifact_uri=rawout.relative_to(ROOT).as_posix(), raw_artifact_sha256=file_hash(rawout), rows=rows, summary=summary,
        exhaustive_small_problem_cohorts=enumeration, exact_pair_row_sum_checks=30, direct_mse_identity_checks=36,
        new_training_or_forward_passes=0, new_independent_performance_runs=0, formal_additional_cost=None,
        gate='Noise interpretation only: each3 mean spread/noise Spearman>=.5, exact expected local-noise*time ratio<=.9, total-MSE*time ratio<=1, and all12 observed mean-update cosine>=.95. No fitted noise model, reversed primary, timing/score variants or new F1. Passing would not promote low-spread or erase failed high-spread trial.',
        limitations='Adaptive training-only explanation of an exploratory control. Original8 local-update draws estimate conditional noise/means, not independent FL seeds. Exact probabilities and duration do not remove finite-MC uncertainty. Bias-corrected variance components can be negative and are reported unclipped. MSE targets the uniform conditional update mean, not Macro-F1. Original costs omit unmeasured one-time statistics/messages/selection. No new open, confirmation or test inference; no full-budget policy implemented.')
    write_json(output, result)
    print(json.dumps(dict(pass_noise_interpretation=bool(passed), summary=summary)), flush=True)


if __name__ == '__main__':
    main()
