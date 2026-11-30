"""Decompose a failed noise proxy; no new selector or fitted correction.

Replay the existing 12 x 30 x 8 independent local updates with read-only
backward hooks. Separate historical staleness, serial covariance, and mean
local-path drift using a finite-sample identity. These are repeated probes,
not new FL seeds or evidence of a Macro-F1 gain.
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


def decompose(g):
    """g[repeat, step, parameter]; unbiased across-repeat covariances."""
    import numpy as np
    r, k, _ = g.shape
    step_mean = g.mean(0)
    residual = g - step_mean[None, :, :]
    cov = np.einsum('rsi,rti->st', residual, residual) / (r - 1)
    diagonal = float(np.trace(cov) / k**2)
    variance_mean = float(cov.sum() / k**2)
    serial = variance_mean - diagonal
    raw_drift = float(np.square(step_mean-step_mean.mean(0)).sum())
    # Remove sampling noise of the estimated step means; do not clip negatives.
    drift = (raw_drift - (np.trace(cov)-k*variance_mean)/r) / (k*(k-1))
    dispersion = float(np.square(g-g.mean(1, keepdims=True)).sum() / (r*k*(k-1)))
    covariance_excess = -k/(k-1)*serial
    identity_error = dispersion-variance_mean-covariance_excess-drift
    assert abs(identity_error) < 1e-10 * max(1., dispersion)
    return dict(variance_mean=variance_mean, diagonal_variance=diagonal,
                serial_covariance=serial, drift_unbiased=float(drift),
                covariance_excess=covariance_excess,
                current_dispersion_over_K=dispersion,
                identity_error=float(identity_error), step_covariance_trace=cov.tolist())


def main():
    configure_cpu_runtime(ROOT, 11)
    import numpy as np
    import torch
    from benchmark.data import load_prepared
    from benchmark.model import build_model
    from benchmark.trainer import train_local

    output = ROOT/'agents/zzr/evidence/local-noise-decomposition.json'
    rawout = ROOT/'artifacts/zzr-diagnostics/local-noise-decomposition-v1.npz'
    if output.exists() or rawout.exists():
        raise FileExistsError('Preserve original diagnostic and raw gradients')
    source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    uri = Path(__file__).relative_to(ROOT).as_posix()
    assert subprocess.check_output(['git', 'show', source+':'+uri], cwd=ROOT) == Path(__file__).read_bytes()
    evidence = [load_json(ROOT/'agents/zzr/evidence'/name) for name in
                ['covariance-path-diagnosis.json', 'prototype-noise-floor-diagnosis.json',
                 'gradient-noise-diagnosis.json']]
    for e in evidence:
        assert file_hash(ROOT/e['raw_artifact_uri']) == e['raw_artifact_sha256']
    states = np.load(ROOT/evidence[0]['raw_artifact_uri'], allow_pickle=False)
    draws = np.load(ROOT/evidence[1]['raw_artifact_uri'], allow_pickle=False)
    history = load_json(ROOT/evidence[2]['raw_artifact_uri'])
    cfg = load_json(ROOT/'configs/benchmark/hapt_v1.json')
    data = load_prepared(ROOT, scenario='natural_heterogeneous', evaluation_stage='development')
    model = build_model(cfg)
    k = cfg['training']['local_steps']; lr = cfg['training']['initial_learning_rate']
    assert k == 4 and lr == .1 and sorted(data.train) == list(range(1, 31))

    def unflatten(a):
        offset = 0; state = {}
        for name, value in model.state_dict().items():
            size = value.numel()
            state[name] = torch.tensor(a[offset:offset+size], dtype=value.dtype).reshape(value.shape)
            offset += size
        assert offset == len(a) == 3526
        return state

    def flat(state):
        return torch.cat([v.detach().flatten() for v in state.values()]).double().numpy()

    # Non-random algebra tests: pure drift, iid orthogonal noise, cancellation.
    toy = np.zeros((8, 4, 3)); toy[:, :, 0] = np.arange(4)
    a = decompose(toy)
    assert a['variance_mean'] == 0 and a['drift_unbiased'] > 0
    toy[:] = 0; toy[:, 0, 0] = np.arange(8); toy[:, 1, 0] = -np.arange(8)
    a = decompose(toy)
    assert abs(a['variance_mean']) < 1e-12 and a['serial_covariance'] < 0
    toy = np.zeros((8, 4, 3))
    signs = np.array([[(-1.)**((i & j).bit_count()) for j in (1, 2, 3, 4)] for i in range(8)])
    toy[:, :, 0] = signs
    a = decompose(toy)
    assert abs(a['serial_covariance']) < 1e-12

    rows = []; arrays = {}; probes = 0; max_update_error = 0.; max_noise_relative_error = 0.
    start, cpu = time.perf_counter(), time.process_time()
    for seed in (11, 22, 33):
        observations = next(row['observations'] for row in history['rows'] if row['seed'] == seed)
        for rnd in (25, 50, 75, 100):
            current = unflatten(states[f'model_{seed}_{rnd}'])
            server = unflatten(states[f'server_{seed}_{rnd}'])
            latest = {}
            for obs in observations:
                if obs['round'] < rnd: latest[obs['client']] = obs
            clients = []; block = []
            for client in range(1, 31):
                control = unflatten(states[f'controls_{seed}_{rnd}'][client-1])
                gradients = []
                for rep in range(8):
                    model.load_state_dict(current)
                    captured = {name: [] for name, _ in model.named_parameters()}
                    handles = []
                    for name, param in model.named_parameters():
                        def hook(gradient, name=name):
                            captured[name].append(gradient.detach().clone())
                        handles.append(param.register_hook(hook))
                    generator = torch.Generator().manual_seed(20261130+seed*1000000+rnd*1000+client*10+rep)
                    global_rng = torch.random.get_rng_state().clone()
                    try:
                        result = train_local(model, data.train[client], generator, cfg,
                                             server_control=server, client_control=control)
                    finally:
                        for handle in handles: handle.remove()
                    assert result['steps'] == k and torch.equal(global_rng, torch.random.get_rng_state())
                    update = flat(current)-flat(model.state_dict())
                    np.testing.assert_array_equal(update, draws[f'full_update_samples_{seed}_{rnd}'][client-1, rep])
                    g = torch.stack([torch.cat([captured[n][s].flatten() for n in captured]) for s in range(k)]).double().numpy()
                    predicted = k*lr*(g.mean(0)+flat(server)-flat(control))
                    error = float(np.max(np.abs(predicted-update)))
                    assert error < 1e-6
                    max_update_error = max(error, max_update_error)
                    gradients.append(g); probes += 1
                g = np.array(gradients); block.append(g)
                result = decompose(g)
                u = draws[f'full_update_samples_{seed}_{rnd}'][client-1]
                original_noise = float(np.square(u-u.mean(0)).sum()/7/(k*lr)**2)
                rel = abs(result['variance_mean']/original_noise-1)
                assert rel < 1e-5
                max_noise_relative_error = max(rel, max_noise_relative_error)
                h = latest[client]['variance']/k
                result.update(client=client, historical_dispersion_over_K=h,
                              original_update_control_variance=original_noise,
                              historical_minus_current_dispersion=h-result['current_dispersion_over_K'],
                              last_observed_round=latest[client]['round'])
                clients.append(result)
            arrays[f'uncorrected_gradients_{seed}_{rnd}'] = np.array(block, dtype=np.float32)
            names = ['variance_mean', 'diagonal_variance', 'serial_covariance', 'drift_unbiased',
                     'covariance_excess', 'current_dispersion_over_K', 'historical_dispersion_over_K',
                     'historical_minus_current_dispersion']
            sums = {name: sum(c[name] for c in clients) for name in names}
            excess = sums['historical_dispersion_over_K']-sums['variance_mean']
            assert excess > 0
            row = dict(seed=seed, round=rnd, sums=sums, clients=clients,
                       covariance_share_of_historical_excess=sums['covariance_excess']/excess,
                       drift_share_of_historical_excess=sums['drift_unbiased']/excess,
                       stale_share_of_historical_excess=sums['historical_minus_current_dispersion']/excess,
                       current_proxy_to_noise=sums['current_dispersion_over_K']/sums['variance_mean'])
            rows.append(row)
            print(json.dumps({key: row[key] for key in ('seed', 'round', 'current_proxy_to_noise',
                  'covariance_share_of_historical_excess', 'drift_share_of_historical_excess',
                  'stale_share_of_historical_excess')}), flush=True)
    summary = []
    for seed in (11, 22, 33):
        rs = [r for r in rows if r['seed'] == seed]
        sums = {name: sum(r['sums'][name] for r in rs) for name in names}
        excess = sums['historical_dispersion_over_K']-sums['variance_mean']
        summary.append(dict(seed=seed, sums=sums,
            covariance_share=sums['covariance_excess']/excess,
            drift_share=sums['drift_unbiased']/excess,
            stale_share=sums['historical_minus_current_dispersion']/excess,
            current_proxy_to_noise=sums['current_dispersion_over_K']/sums['variance_mean']))
    passed = (all(s['covariance_share'] > .5 for s in summary)
              and sum(r['covariance_share_of_historical_excess'] > .5 for r in rows) >= 9
              and all(r['sums']['serial_covariance'] < 0 for r in rows))
    np.savez_compressed(rawout, **arrays)
    source_paths = [uri, 'benchmark/trainer.py', 'benchmark/model.py', 'benchmark/data.py',
                    'configs/benchmark/hapt_v1.json']
    write_json(output, dict(pass_serial_correlation_explanation=bool(passed), source_commit=source,
        source_hashes={p:file_hash(ROOT/p) for p in source_paths},
        raw_artifact_uri=rawout.relative_to(ROOT).as_posix(), raw_artifact_sha256=file_hash(rawout),
        inputs=[dict(uri=e['raw_artifact_uri'], sha256=e['raw_artifact_sha256']) for e in evidence],
        rows=rows, summary=summary, exact_original_update_bridges=probes,
        repeated_diagnostic_local_runs=probes, repeated_real_sgd_steps=k*probes,
        new_independent_draws=0, new_independent_performance_runs=0,
        max_reconstructed_update_error=max_update_error, max_noise_relative_error=max_noise_relative_error,
        wall_seconds=time.perf_counter()-start, cpu_seconds=time.process_time()-cpu,
        gate='Explanatory hypothesis only: negative serial covariance at all12 states; its finite-sample contribution exceeds 50% of historical proxy excess for all3 pooled seeds and at least9/12 states. No policy or fitted scale is authorized by passing.',
        limitations='Eight repeats have substantial MC uncertainty. Drift correction is unbiased across repeats and can be negative; retain it. Historical minus current dispersion includes staleness and single-path observation noise, not a pure causal age effect. Read-only hooks replay exactly the same 2880 original updates, no new independent streams or FL scores. The diagnostic current unselected gradients are not free policy information. No formal cost or deployable feedback estimator has been established.'))
    print(json.dumps(dict(pass_serial_correlation_explanation=bool(passed), summary=summary,
                          exact_bridges=probes, wall_seconds=time.perf_counter()-start)), flush=True)


if __name__ == '__main__':
    main()
