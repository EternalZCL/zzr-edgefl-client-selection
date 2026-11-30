"""One-round exclusion, evaluated with frozen training-only counterfactuals.

No cooldown-length search or new local probes. Integration is exact over
selection probabilities and uses the existing eight independent draws/client.
"""
import itertools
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
from agents.zzr.reporting.control_noise_calibration_diagnosis import expected_centered


def inclusions(n, allowed, k):
    import numpy as np
    m = len(allowed)
    assert m >= k and len(set(allowed)) == m
    p = np.zeros(n)
    pair = np.zeros((n, n))
    p[allowed] = k / m
    pair[np.ix_(allowed, allowed)] = k * (k - 1) / (m * (m - 1))
    np.fill_diagonal(pair, p)
    return p, pair


def update_mse(samples, p, pair, k):
    """Unbiased estimated full-update MSE about the population conditional mean."""
    import numpy as np
    n, repeats, _ = samples.shape
    means = samples.mean(1)
    within = np.square(samples - means[:, None, :]).sum((1, 2)) / (repeats - 1)
    coefficients = pair / k**2 - (p[:, None] + p[None, :]) / (k*n) + 1/n**2
    observed = float(np.sum(coefficients * (means @ means.T)))
    correction = float(np.diag(coefficients) @ within / repeats)
    noise = float(p @ within / k**2)
    return {'between_and_bias': observed - correction, 'local_noise': noise,
            'total_mse': observed - correction + noise}


def check_identity():
    import numpy as np
    rng = np.random.default_rng(20261130)
    e = rng.normal(size=(5, 3))
    d = rng.normal(size=(5, 3, 3))
    for allowed in [list(range(5)), [1, 2, 3, 4]]:
        p, pair = inclusions(5, allowed, 2)
        values = []
        for chosen in itertools.combinations(allowed, 2):
            for draws in itertools.product(range(3), repeat=2):
                after = e.copy()
                for i, rep in zip(chosen, draws):
                    after[i] += d[i, rep]
                values.append(float(np.square(after-after.mean(0)).sum()))
        expected = expected_centered(e, d.mean(1), np.square(d).sum(2).mean(1), p, pair)
        assert abs(expected - float(np.mean(values))) < 1e-12


def main():
    configure_cpu_runtime(ROOT, 11)
    import numpy as np
    import torch
    from benchmark.simulator import scaffold_controls
    output = ROOT/'agents/zzr/evidence/one-round-cooldown-diagnosis.json'
    if output.exists():
        raise FileExistsError('Retain original diagnostic')
    source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    sources = []
    for name in ['one_round_cooldown_diagnosis.py', 'control_noise_calibration_diagnosis.py']:
        path = ROOT/'agents/zzr/reporting'/name
        uri = path.relative_to(ROOT).as_posix()
        assert subprocess.check_output(['git', 'show', source+':'+uri], cwd=ROOT) == path.read_bytes()
        sources.append({'uri': uri, 'sha256': file_hash(path)})
    inputs, archives = [], []
    for name in ['prototype-noise-floor-diagnosis.json', 'covariance-path-diagnosis.json', 'control-staleness-diagnosis.json']:
        path = ROOT/'agents/zzr/evidence'/name
        evidence = load_json(path)
        uri, sha = evidence['raw_artifact_uri'], evidence['raw_artifact_sha256']
        assert file_hash(ROOT/uri) == sha
        inputs.extend([{'uri': path.relative_to(ROOT).as_posix(), 'sha256': file_hash(path)},
                       {'uri': uri, 'sha256': sha}])
        archives.append(np.load(ROOT/uri, allow_pickle=False))
    samples_archive, states, gradients = archives
    start, cpu = time.perf_counter(), time.process_time()
    check_identity()
    rows = []
    for index, seed in enumerate((11, 22, 33), 1):
        folder = ROOT/'artifacts'/f'zzr-r27-phased-forecast-v1-{index:03d}'
        logpath = folder/'rounds.jsonl'
        logs = [json.loads(line) for line in logpath.read_text(encoding='utf-8').splitlines()]
        # The independently captured control age proves alignment to the prior round.
        inputs.append({'uri': logpath.relative_to(ROOT).as_posix(), 'sha256': file_hash(logpath)})
        for rnd in (25, 50, 75, 100):
            key = f'{seed}_{rnd}'
            previous = sorted(c-1 for c in logs[rnd-2]['selected_clients'])
            assert logs[rnd-2]['round'] == rnd-1
            np.testing.assert_array_equal(np.flatnonzero(gradients[f'age_{key}'] == 1), previous)
            allowed = [i for i in range(30) if i not in previous]
            draws = samples_archive[f'full_update_samples_{key}']
            assert draws.shape == (30, 8, 3526)
            control = states[f'controls_{key}'][:, -390:]
            np.testing.assert_array_equal(control, gradients[f'control_{key}'])
            server = states[f'server_{key}'][-390:]
            # Reproduce original option-II float32 operation order, then analyze in float64.
            fresh = (control.astype(np.float32)[:, None, :] - server.astype(np.float32)
                     + draws[:, :, -390:].astype(np.float32) / np.float32(.4)).astype(np.float64)
            current = states[f'model_{key}'][-390:].astype(np.float32)
            for rep in range(8):
                local = (current.astype(np.float64) - draws[0, rep, -390:]).astype(np.float32)
                real, _ = scaffold_controls({'head': torch.from_numpy(current)}, {'head': torch.from_numpy(local)},
                    {'head': torch.from_numpy(server.astype(np.float32))},
                    {'head': torch.from_numpy(control[0].astype(np.float32))}, 4, .1)
                np.testing.assert_array_equal(real['head'].double().numpy(), fresh[0, rep])
            error = control - gradients[f'current_gradient_{key}']
            delta = fresh - control[:, None, :]
            mu = delta.mean(1)
            norm = np.square(delta).sum(2)
            moment = norm.mean(1)
            modes = {'uniform': inclusions(30, list(range(30)), 6),
                     'cooldown': inclusions(30, allowed, 6)}
            values = {name: expected_centered(error, mu, moment, *inc) for name, inc in modes.items()}
            dp = modes['uniform'][0] - modes['cooldown'][0]
            dj = modes['uniform'][1] - modes['cooldown'][1]
            np.fill_diagonal(dj, 0.)
            a = 2*dp[:, None]*(error-error.mean(0)) - 2/30*(dj@mu)
            b = (1-1/30)*dp
            influence = ((delta-mu[:, None, :])*a[:, None, :]).sum(2) + (norm-moment[:, None])*b[:, None]
            se = math.sqrt(float(influence.var(1, ddof=1).sum()/8))
            mm, qq = mu.copy(), moment.copy()
            mm[0], qq[0] = delta[0, 1:].mean(0), norm[0, 1:].mean()
            deleted = expected_centered(error, mm, qq, *modes['uniform']) - expected_centered(error, mm, qq, *modes['cooldown'])
            diff = values['uniform'] - values['cooldown']
            assert abs(deleted - (diff-influence[0, 0]/7)) < 1e-10
            average = draws.mean(1)
            u, c = average.mean(0), average[allowed].mean(0)
            cosine = float(u@c / np.linalg.norm(u) / np.linalg.norm(c))
            row = {'seed': seed, 'round': rnd, 'excluded_previous_clients': [i+1 for i in previous],
                   'centered_before': float(np.square(error-error.mean(0)).sum()),
                   'expected_centered_after': values, 'cooldown_to_uniform': values['cooldown']/values['uniform'],
                   'uniform_minus_cooldown': diff, 'approx_mc_se_difference': se,
                   'conditional_mean_update_cosine': cosine,
                   'full_update_mse': {name: update_mse(draws, *inc, 6) for name, inc in modes.items()}}
            rows.append(row)
            print(json.dumps({k: row[k] for k in ['seed', 'round', 'cooldown_to_uniform', 'conditional_mean_update_cosine']}), flush=True)
    summary = []
    for seed in (11, 22, 33):
        group = [r for r in rows if r['seed'] == seed]
        summary.append({'seed': seed,
            'cooldown_to_uniform': sum(r['expected_centered_after']['cooldown'] for r in group)/sum(r['expected_centered_after']['uniform'] for r in group),
            'full_update_mse_ratio': sum(r['full_update_mse']['cooldown']['total_mse'] for r in group)/sum(r['full_update_mse']['uniform']['total_mse'] for r in group)})
    lower = sum(r['uniform_minus_cooldown'] for r in rows) - 1.96*math.sqrt(sum(r['approx_mc_se_difference']**2 for r in rows))
    passed = (all(r['cooldown_to_uniform'] <= .95 for r in summary)
              and sum(r['cooldown_to_uniform'] < 1 for r in rows) >= 9
              and all(r['conditional_mean_update_cosine'] >= .95 for r in rows) and lower > 0)
    write_json(output, {'pass': bool(passed), 'source_commit': source, 'sources': sources,
        'inputs': inputs, 'rows': rows, 'summary': summary, 'pooled_mc_lower95_difference': lower,
        'new_training_steps': 0, 'new_data_forwards': 0, 'new_independent_performance_runs': 0,
        'formal_selector_fee': None, 'finite_enumeration_identity_verified': True,
        'exact_float32_optionII_checks': 96, 'exact_previous_round_age_checks': 12,
        'wall_seconds': time.perf_counter()-start, 'cpu_seconds': time.process_time()-cpu,
        'gate': 'All3 pooled centered control-error cooldown/uniform<=.95; >=9/12 states improve; all12 conditional full-update mean cosines>=.95; pooled MC-only lower95 improvement>0. No cooldown-length or threshold search.',
        'limitations': 'Fixed-model, canonical-trajectory training-only counterfactual; new gradients remain offline oracle information, never selector input. Eight independent draws/client reused, not new seeds. MC lower bound excludes trajectory uncertainty and is approximate; finite-MC conditional mean cosine is descriptive. Float32 optionII is reconstructed exactly. Refresh error at the old global model is not next-round error and is not a Macro-F1 guarantee. One-round exclusion has uniform stationary marginals but conditionally biased cohorts. New selector overhead unmeasured; no free cost or formal performance claim.'})
    print(json.dumps({'pass': bool(passed), 'summary': summary, 'pooled_mc_lower95_difference': lower}), flush=True)


if __name__ == '__main__':
    main()
